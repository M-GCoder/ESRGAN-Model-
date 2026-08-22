import matplotlib.pyplot as plt

def show_comparison(lr, sr, hr=None):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("Low Resolution")
    plt.imshow(lr)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Super Resolved")
    plt.imshow(sr)
    plt.axis("off")

    if hr is not None:
        plt.subplot(1, 3, 3)
        plt.title("High Resolution (GT)")
        plt.imshow(hr)
        plt.axis("off")

    plt.show()