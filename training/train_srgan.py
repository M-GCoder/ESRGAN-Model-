import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layer # type:ignore
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Assuming your Generator model architecture is compatible or can be re-implemented in Keras
# If you have the exact architecture, re-define it here using Keras layers.
# For example, a common SRGAN-like generator (adjust to match your PyTorch version):
def build_generator():
    def residual_block(x):
        res = layers.Conv2D(64, 3, padding="same")(x)
        res = layers.BatchNormalization()(res)
        res = layers.PReLU(shared_axes=[1, 2])(res)
        res = layers.Conv2D(64, 3, padding="same")(res)
        res = layers.BatchNormalization()(res)
        return layers.Add()([x, res])

    inputs = layers.Input(shape=(None, None, 3))  # Flexible size for LR input

    x = layers.Conv2D(64, 9, padding="same")(inputs)
    x = layers.PReLU(shared_axes=[1, 2])(x)
    skip = x

    for _ in range(16):  # Typical SRGAN has 16 residual blocks
        x = residual_block(x)

    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, skip])

    x = layers.Conv2D(256, 3, padding="same")(x)
    x = layers.Lambda(lambda t: tf.nn.depth_to_space(t, 2))(x)  # Upsample x2
    x = layers.PReLU(shared_axes=[1, 2])(x)

    x = layers.Conv2D(256, 3, padding="same")(x)
    x = layers.Lambda(lambda t: tf.nn.depth_to_space(t, 2))(x)  # Upsample x2 again (x4 total)
    x = layers.PReLU(shared_axes=[1, 2])(x)

    outputs = layers.Conv2D(3, 9, padding="same", activation="tanh")(x)
    return keras.Model(inputs, outputs)

# 1️⃣ Setup device (strategy for GPU/CPU)
strategy = tf.distribute.MirroredStrategy()  # Uses GPU if available
print(f"Running on {strategy.num_replicas_in_sync} devices")

# 2️⃣ Dataset (custom tf.data pipeline for paired HR images, on-the-fly LR patches)
HR_PATH = "/content/Project_05/data/raw/HR"
PATCH_SIZE = 64  # HR patch size (LR will be smaller if downscaling, but here random crop)

def load_and_preprocess(hr_path):
    hr_image = tf.io.read_file(hr_path)
    hr_image = tf.image.decode_png(hr_image, channels=3)  # or decode_jpeg if JPEG
    hr_image = tf.cast(hr_image, tf.float32) / 127.5 - 1.0  # Normalize to [-1, 1]

    # Random crop to patch_size (augmentation + fixed size)
    hr_patch = tf.image.random_crop(hr_image, [PATCH_SIZE, PATCH_SIZE, 3])

    # For simple case (bicubic downscale x4), create LR by resizing
    lr_patch = tf.image.resize(hr_patch, [PATCH_SIZE // 4, PATCH_SIZE // 4],
                               method=tf.image.ResizeMethod.BICUBIC)

    return lr_patch, hr_patch

hr_files = tf.io.gfile.glob(os.path.join(HR_PATH, "*.*"))  # Adjust extension if needed
dataset = tf.data.Dataset.from_tensor_slices(hr_files)
dataset = dataset.shuffle(1000).repeat()
dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.batch(16)  # Adjust batch_size (16 common, increase if GPU memory allows)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# 3️⃣ Create model (inside strategy scope for multi-GPU)
with strategy.scope():
    model = build_generator()
    model.summary()  # Check architecture

# 4️⃣ Loss & Optimizer
with strategy.scope():
    criterion = keras.losses.MeanAbsoluteError()  # L1 loss
    optimizer = keras.optimizers.Adam(learning_rate=1e-4)

# 5️⃣ Ensure checkpoint folder exists
checkpoint_dir = "/content/Project_05/experiments/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, "generator.keras")  # Keras format

# 6️⃣ Training loop (using tf.function for speed)
@tf.function
def train_step(lr, hr):
    with tf.GradientTape() as tape:
        sr = model(lr, training=True)
        loss = criterion(hr, sr)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

epochs = 5
steps_per_epoch = 200  # Adjust based on dataset size (e.g., len(hr_files) // batch_size)

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")
    batch_idx = 0
    for lr_batch, hr_batch in dataset.take(steps_per_epoch):
        loss = strategy.run(train_step, args=(lr_batch, hr_batch))
        loss = strategy.reduce(tf.distribute.ReduceOp.MEAN, loss, axis=None)

        batch_idx += 1
        if batch_idx % 5 == 0:
            print(f"Batch {batch_idx} Loss {loss:.4f}")

    # 7️⃣ Save weights after each epoch
    model.save(checkpoint_path)
    print(f"✅ Saved generator weights for epoch {epoch+1}")

print("✅ Training Finished")