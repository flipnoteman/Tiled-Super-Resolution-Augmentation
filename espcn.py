### This code is adapted from this repository: https://github.com/leftthomas/ESPCN
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 2

def bicubic(x, scale=SCALE):
    return F.interpolate(x, scale_factor=scale, mode='bicubic', align_corners=False)

ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh}

class ESPCN(nn.Module):
    """3-layer ESPCN: conv5x5(64) -> conv3x3(32) -> conv3x3(out*r^2) -> PixelShuffle(r).

    residual=True  (default, the original notebook model): output = net(x) + bicubic(x).
    residual=False (direct output, as in Shi et al. 2016): output = net(x), no bicubic in the graph.
    activation: 'relu' (default, notebook model) or 'tanh' (Shi et al.'s final model).
    Neither option adds parameters, so the state_dict keys/shapes are the same for every setting
    and existing checkpoints (residual, relu) still load with strict=True.
    """
    def __init__(self, upscale_factor, in_channels=3, out_channels=3, residual=True, activation='relu'):
        super().__init__() # calling lets it keep track of layers below

        self.scale = upscale_factor
        self.out_channels = out_channels
        self.residual = residual
        act = ACTIVATIONS[activation]
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, padding=2), act(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1), act(),
            nn.Conv2d(32, out_channels * upscale_factor**2, kernel_size=3, padding=1),
            nn.PixelShuffle(upscale_factor),
        )

    @property
    def last_conv(self):
        return self.net[4]

    def forward(self, x):
        out = self.net(x)
        if self.residual:
            out = out + bicubic(x[:, :self.out_channels], self.scale)
        return out


###### Colour conversion (ITU-R BT.601, MATLAB rgb2ycbcr convention, values in [0, 1]) ######
# Y in [16/255, 235/255], Cb/Cr in [16/255, 240/255]. This is the convention SR papers (incl. Shi et al.)
# use for luminance-only training and Y-channel PSNR.
_RGB2YCBCR = torch.tensor([[65.481, 128.553, 24.966],
                           [-37.797, -74.203, 112.0],
                           [112.0, -93.786, -18.214]]) / 255.0
_YCBCR_OFFSET = torch.tensor([16.0, 128.0, 128.0]) / 255.0

def rgb_to_ycbcr(x):
    """(B, 3, H, W) RGB in [0, 1] -> (B, 3, H, W) YCbCr in [0, 1] (BT.601 studio range)."""
    m = _RGB2YCBCR.to(x)
    return torch.einsum('ij,bjhw->bihw', m, x) + _YCBCR_OFFSET.to(x)[None, :, None, None]

def ycbcr_to_rgb(x):
    """Inverse of rgb_to_ycbcr."""
    m = torch.linalg.inv(_RGB2YCBCR.double()).to(x)
    return torch.einsum('ij,bjhw->bihw', m, x - _YCBCR_OFFSET.to(x)[None, :, None, None])

def rgb_to_y(x):
    return rgb_to_ycbcr(x)[:, :1]


class PaperESPCN(nn.Module):
    """Paper-style ESPCN (Shi et al., arXiv:1609.05158): the network super-resolves only the luminance (Y)
    of YCbCr, with tanh activations and direct output (no skip). Cb/Cr are bicubic-upsampled, as in the
    standard luminance-only SR protocol. Takes and returns RGB in [0, 1] so it can be scored with the same
    RGB metrics as the other models; train it with an MSE loss on `forward_y` (Y in, Y out).
    """
    def __init__(self, upscale_factor):
        super().__init__()
        self.scale = upscale_factor
        self.core = ESPCN(upscale_factor, in_channels=1, out_channels=1, residual=False, activation='tanh')

    @property
    def last_conv(self):
        return self.core.last_conv

    def forward_y(self, y):
        return self.core(y)

    def forward(self, x):
        ycc = rgb_to_ycbcr(x[:, :3])
        y_sr = self.core(ycc[:, :1])
        cbcr = bicubic(ycc[:, 1:3], self.scale)
        return ycbcr_to_rgb(torch.cat([y_sr, cbcr], dim=1))


if __name__ == '__main__':
    model = ESPCN(upscale_factor=4)
    lr = torch.rand(1, 3, 240, 320)
    sr = model(lr)
    print("in:", tuple(lr.shape), "out:", tuple(sr.shape))
    print("parameters:", sum(p.numel() for p in model.parameters()))
