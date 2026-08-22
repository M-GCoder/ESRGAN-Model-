# Inference script placeholder
import torch
import cv2
import argparse
import numpy as np
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from models.generator import Generator

device = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(weights_path):
    model = Generator(scale_factor=4).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model

def preprocess(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)

def postprocess(tensor):
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to LR image")
    parser.add_argument("--output", default="output.png")
    parser.add_argument(
        "--weights",
        default="experiments/checkpoints/generator.pth"
    )
    args = parser.parse_args()

    model = load_model(args.weights)
    lr_tensor = preprocess(args.input)

    with torch.no_grad():
        sr_tensor = model(lr_tensor)

    sr_image = postprocess(sr_tensor)
    cv2.imwrite(args.output, cv2.cvtColor(sr_image, cv2.COLOR_RGB2BGR))

    print(f"✅ Super-resolved image saved to: {args.output}")

if __name__ == "__main__":
    main()