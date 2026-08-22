import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers #type:ignore

def ResidualBlock(channels):
    """
    Keras version of the ResidualBlock from your PyTorch code.
    Returns a function that can be used in Sequential or Functional API.
    """
    def block(x):
        shortcut = x

        x = layers.Conv2D(channels, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.PReLU(shared_axes=[1, 2])(x)

        x = layers.Conv2D(channels, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)

        return layers.Add()([shortcut, x])

    return block


def build_generator(scale_factor=4, num_residuals=16):
    """
    Exact TensorFlow/Keras translation of your PyTorch Generator class.
    - scale_factor must be a power of 2 (e.g., 2, 4, 8)
    - Uses PixelShuffle equivalent via depth_to_space
    - Output activation: tanh (range [-1, 1])
    """

    inputs = layers.Input(shape=(None, None, 3))  # Flexible LR input size

    # Initial convolution
    x = layers.Conv2D(64, 9, padding="same")(inputs)
    x = layers.PReLU(shared_axes=[1, 2])(x)
    initial = x  # Save for skip connection

    # Residual blocks
    for _ in range(num_residuals):
        x = ResidualBlock(64)(x)

    # Mid convolution + skip connection
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, initial])

    # Upsampling layers (log2(scale_factor) times upsample x2)
    for _ in range(scale_factor // 2):
        x = layers.Conv2D(256, 3, padding="same")(x)           # 64 -> 256 channels
        x = layers.Lambda(lambda t: tf.nn.depth_to_space(t, 2))(x)  # PixelShuffle equivalent
        x = layers.PReLU(shared_axes=[1, 2])(x)

    # Final output convolution
    outputs = layers.Conv2D(3, 9, padding="same")(x)
    outputs = layers.Activation("tanh")(outputs)  # Same as torch.tanh

    model = keras.Model(inputs=inputs, outputs=outputs, name="Generator")
    return model


# Example usage
if __name__ == "__main__":
    generator = build_generator(scale_factor=4, num_residuals=16)
    generator.summary()

    # Test with a dummy low-resolution input
    dummy_lr = tf.random.uniform((1, 64, 64, 3))  # Example 64x64 LR image
    sr = generator(dummy_lr)
    print("Output shape:", sr.shape)  # Should be (1, 256, 256, 3) for x4 upscaling