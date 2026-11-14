### This code is adapted from this repository: https://github.com/leftthomas/ESPCN
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 2

def bicubic(x, scale=SCALE):
    return F.interpolate(x, scale_factor=scale, mode='bicubic', align_corners=False)

class ESPCN(nn.Module):
    def __init__(self, upscale_factor, in_channels=3, out_channels=3):
        super().__init__() # calling lets it keep track of layers below

        self.scale = upscale_factor
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, padding=2), nn.ReLU(), # ReLU instead of TANH
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, out_channels * upscale_factor**2, kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor),
        )

    def forward(self, x):
        # Skip connection upsamples only the colour channels; extra input channels (G-buffer) feed the network alone
        return self.net(x) + bicubic(x[:, :self.out_channels], self.scale)

if __name__ == '__main__':
    model = ESPCN(upscale_factor=4)
    lr = torch.rand(1, 3, 240, 320)
    sr = model(lr)
    print("in:", tuple(lr.shape), "out:", tuple(sr.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))

