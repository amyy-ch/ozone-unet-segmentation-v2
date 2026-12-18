"""U-Net used in the paper (same layers as the training notebooks, so saved weights load unchanged).

Four encoder levels with 32, 64, 128 and 256 channels, a 512-channel bottleneck, and a 1-channel output.
7,763,041 trainable parameters.
"""
import os
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.encoders, self.decoders, self.upconvs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.decoders.append(DoubleConv(f * 2, f))
        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, skips[::-1]):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([skip, x], dim=1))
        return self.final(x)


def load_model(checkpoint, device="cpu"):
    model = UNet()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()


# Patch file names look like  SnapBean.OzoneInjury.11_p0055_r1152_c2688.jpg
#   species . condition . photo number _p patch index _r row offset _c column offset
PATCH_NAME = re.compile(r"^(?P<photo>(?P<species>[A-Za-z]+)\.(?P<cond>[A-Za-z]+)\.(?P<num>\d+))"
                        r"_p(?P<p>\d+)_r(?P<r>\d+)_c(?P<c>\d+)\.jpg$")


from label_rule import LABEL_THRESHOLD, binarize_label  # noqa: E402,F401
