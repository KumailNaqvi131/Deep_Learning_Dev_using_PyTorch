"""
Chapter 9 — PyTorch in the Wild
Topic 4: Generative Adversarial Networks (GANs)

Book sections: "An Introduction to GANs", "The Forger and the Critic",
               "Training a GAN", "The Dangers of Mode Collapse", "ESRGAN"

Two networks play a game:
  * Generator G   : random noise -> fake image       ("the forger")
  * Discriminator D: image -> real or fake?           ("the critic")
D learns to spot fakes; G learns to fool D.

Run:
    python 04_gan.py                # 3000 steps, a few minutes on a GPU
    python 04_gan.py --steps 8000   # better samples
    -> outputs/gan_samples_step_*.png
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms

from common import get_device, make_image_dataset, outputs_dir, set_seed

OUT = outputs_dir(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=3000, help="training iterations")
args = parser.parse_args()
set_seed(0)
device = get_device()
LATENT = 64

# Real data: ALL our 32x32 cats & fish (GANs are hungry), scaled to [-1, 1]
# to match the generator's tanh output. Flips double the variety.
tf = transforms.Compose([transforms.Resize((32, 32)), transforms.RandomHorizontalFlip(),
                         transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
root = make_image_dataset()
data = torch.utils.data.ConcatDataset(
    [datasets.ImageFolder(root / split, transform=tf) for split in ("train", "val", "test")])
loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True, drop_last=True)


def forever(loader):
    """Yield batches endlessly: GANs are usually trained for N steps, not N epochs."""
    while True:
        yield from loader


class Generator(nn.Module):              # DCGAN-style: noise [B,64,1,1] -> image [B,3,32,32]
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(LATENT, 256, 4, 1, 0), nn.BatchNorm2d(256), nn.ReLU(True),   # 4x4
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),      # 8x8
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),        # 16x16
            nn.ConvTranspose2d(64, 3, 4, 2, 1), nn.Tanh())                                  # 32x32

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):          # image [B,3,32,32] -> one "realness" score
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),                             # 16x16
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),      # 8x8
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),     # 4x4
            nn.Conv2d(256, 1, 4, 1, 0), nn.Flatten())                                       # 1

    def forward(self, x):
        return self.net(x)


G, D = Generator().to(device), Discriminator().to(device)
# Adam with beta1=0.5 is the standard, stable choice for GANs
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
criterion = nn.BCEWithLogitsLoss()
fixed_noise = torch.randn(32, LATENT, 1, 1, device=device)   # watch the same samples improve

batches = forever(loader)
for step in range(1, args.steps + 1):
    real = next(batches)[0].to(device)
    b = real.size(0)
    # One-sided label smoothing: tell D "real = 0.9", not 1.0, so it can't get
    # over-confident and leave G with no useful gradient (a common GAN trick).
    real_labels = torch.full((b, 1), 0.9, device=device)
    fake_labels = torch.zeros(b, 1, device=device)

    # ---- 1. Train the discriminator: real -> 0.9, fake -> 0 ----------------
    fake = G(torch.randn(b, LATENT, 1, 1, device=device))
    opt_D.zero_grad()
    loss_D = criterion(D(real), real_labels) + criterion(D(fake.detach()), fake_labels)  # detach: don't update G here
    loss_D.backward()
    opt_D.step()

    # ---- 2. Train the generator: make D say "real" (1) for fakes ------------
    opt_G.zero_grad()
    loss_G = criterion(D(fake), torch.ones(b, 1, device=device))
    loss_G.backward()
    opt_G.step()

    if step % 250 == 0 or step == 1:
        print(f"step {step:5d}: loss_D {loss_D.item():.3f}  loss_G {loss_G.item():.3f}")
    if step in (1, args.steps // 4, args.steps // 2, args.steps):
        G.eval()
        with torch.no_grad():
            samples = G(fixed_noise) * 0.5 + 0.5          # [-1,1] -> [0,1]
        G.train()
        torchvision.utils.save_image(samples, OUT / f"gan_samples_step_{step:05d}.png", nrow=8)

print("\nSamples saved in", OUT)
print("""Watch for MODE COLLAPSE: if every sample looks the same, the generator found
one image that fools D and stopped exploring. Fixes include lower learning
rates, label smoothing for D, or other GAN losses (WGAN-GP, hinge loss).
ESRGAN (book) = a GAN whose generator does super-resolution (03_super_resolution.py).""")
