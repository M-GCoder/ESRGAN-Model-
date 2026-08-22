import cv2
import numpy as np

def load_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def save_image(path, image):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, image)

def normalize(img):
    return img.astype(np.float32) / 255.0

def denormalize(img):
    return (img * 255).clip(0, 255).astype(np.uint8)