"""
Chapter 9 — PyTorch in the Wild
Topic 3: "Computer, Enhance!": super-resolution

Book sections: "Computer, Enhance!", "Introduction to Super-Resolution"

Train a network to turn a 64x64 image into a 128x128 one, and compare it with
plain bicubic upscaling. Two ways of upsampling inside a network:
  * nn.ConvTranspose2d (a "learned" upsampling, used in the book)
  * nn.PixelShuffle    (rearranges channels into pixels, used by ESPCN/ESRGAN)

Run:
    python 03_super_resolution.py
    -> outputs/super_resolution.png  (low-res | bicubic | network | original)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms

from common import get_device, make_image_dataset, outputs_dir, set_seed

OUT = outputs_dir(__file__)
set_seed(0)
device = get_device()


class OurFirstSRNet(nn.Module):
    """Features at low resolution -> PixelShuffle x2 -> refine.
    It predicts the DIFFERENCE from bicubic (a residual), which trains fast."""

    def __init__(self, scale=2):
        super().__init__()
        self.scale = scale
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 5, padding=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 3 * scale ** 2, 3, padding=1),
            nn.PixelShuffle(scale),            # [B, 3*4, H, W] -> [B, 3, 2H, 2W]
        )

    def forward(self, low_res):
        upscaled = F.interpolate(low_res, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return upscaled + self.features(low_res)


# Shapes of the two upsampling layers
x = torch.rand(1, 12, 32, 32)
print("PixelShuffle(2):        ", tuple(x.shape), "->", tuple(nn.PixelShuffle(2)(x).shape))
print("ConvTranspose2d(s=2):   ", (1, 64, 32, 32), "->",
      tuple(nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1)(torch.rand(1, 64, 32, 32)).shape))

# High-res targets: our 128x128 images (with random crops for variety); low-res inputs: 64x64
hr_data = datasets.ImageFolder(make_image_dataset() / "train",
                               transform=transforms.Compose([transforms.RandomCrop(96), transforms.RandomHorizontalFlip(),
                                                             transforms.ToTensor()]))
loader = torch.utils.data.DataLoader(hr_data, batch_size=32, shuffle=True)


def downscale(hr):
    return F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False).clamp(0, 1)


def psnr(a, b):
    """Peak signal-to-noise ratio in dB: higher = closer to the original."""
    return (10 * torch.log10(1 / F.mse_loss(a, b))).item()


model = OurFirstSRNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(1, 21):
    for hr, _ in loader:
        hr = hr.to(device)
        optimizer.zero_grad()
        loss = F.l1_loss(model(downscale(hr)), hr)     # pixel loss (L1 gives sharper results than MSE)
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch}: L1 loss {loss.item():.4f}")

model.eval()
# Evaluate on full 128x128 TEST images the network has never seen
test_data = datasets.ImageFolder(make_image_dataset() / "test", transform=transforms.ToTensor())
test_hr = torch.stack([test_data[i][0] for i in range(0, len(test_data), 5)]).to(device)
with torch.no_grad():
    test_sr = model(downscale(test_hr)).clamp(0, 1)
test_bicubic = F.interpolate(downscale(test_hr), scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
print(f"\nTest set ({len(test_hr)} images) PSNR  bicubic: {psnr(test_bicubic, test_hr):.2f} dB"
      f"   network: {psnr(test_sr, test_hr):.2f} dB")

hr = test_hr[:6]
lr_img = downscale(hr)
with torch.no_grad():
    sr = model(lr_img).clamp(0, 1)
bicubic = F.interpolate(lr_img, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
print(f"Shown images PSNR      bicubic: {psnr(bicubic, hr):.2f} dB   network: {psnr(sr, hr):.2f} dB")

nearest = F.interpolate(lr_img, scale_factor=2, mode="nearest")   # show the low-res input big
grid = torch.cat([nearest, bicubic, sr, hr])
torchvision.utils.save_image(grid, OUT / "super_resolution.png", nrow=6)
print("Rows: low-res | bicubic | network | original ->", OUT / "super_resolution.png")
print("\nGANs (next script) and perceptual losses push this further: see ESRGAN.")
