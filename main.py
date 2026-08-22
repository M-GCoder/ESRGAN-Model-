# Entry point
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Super Resolution GAN")
    parser.add_argument(
        "--mode",
        type=str,
        default="inference",
        choices=["train", "inference"],
        help="Mode to run the project"
    )
    args = parser.parse_args()

    if args.mode == "train":
        os.system("python training/train_srgan.py")

    elif args.mode == "inference":
        os.system("python inference/inference.py")

if __name__ == "__main__":
    main()