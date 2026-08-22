# VGG perceptual loss placeholder
import torch.nn as nn
from torchvision.models import vgg19

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(pretrained=True).features[:36]
        self.vgg = vgg.eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.criterion = nn.MSELoss()

    def forward(self, sr, hr):
        return self.criterion(self.vgg(sr), self.vgg(hr))