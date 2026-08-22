# PSNR / SSIM placeholder
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_psnr(sr, hr):
    return peak_signal_noise_ratio(hr, sr, data_range=255)

def calculate_ssim(sr, hr):
    return structural_similarity(
        hr,
        sr,
        channel_axis=2,
        data_range=255
    )