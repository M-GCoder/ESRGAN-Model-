# Dataset loader placeholder
import os
import cv2
import torch
import random
from torch.utils.data import Dataset

class SRDataset(Dataset):
    def __init__(self, hr_dir, scale=4, patch_size=96):
        self.scale = scale
        self.patch_size = patch_size

        self.hr_images = [
            os.path.join(hr_dir, f)
            for f in os.listdir(hr_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

        if len(self.hr_images) == 0:
            raise RuntimeError("No HR images found")

    def __len__(self):
        return len(self.hr_images)

    def __getitem__(self, idx):
        hr = cv2.imread(self.hr_images[idx])
        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)

        h, w, _ = hr.shape

        # 🔒 Ensure image is big enough
        if h < self.patch_size or w < self.patch_size:
            hr = cv2.resize(hr, (self.patch_size, self.patch_size))

        # 🎯 Random crop
        x = random.randint(0, w - self.patch_size)
        y = random.randint(0, h - self.patch_size)
        hr = hr[y:y+self.patch_size, x:x+self.patch_size]

        # 🔽 Create LR image
        lr = cv2.resize(
            hr,
            (self.patch_size // self.scale, self.patch_size // self.scale),
            interpolation=cv2.INTER_CUBIC
        )

        # 🔁 Convert to tensor
        hr = torch.tensor(hr / 255.).permute(2, 0, 1).float()
        lr = torch.tensor(lr / 255.).permute(2, 0, 1).float()

        return lr, hr