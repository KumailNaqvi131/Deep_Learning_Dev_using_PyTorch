"""
Chapter 3 — Convolutional Neural Networks
Topic 4: Batch Normalization

Book section: "BatchNorm"

BatchNorm re-centres each channel to mean 0 / std 1 *inside* the network,
using the statistics of the current batch (training) or running averages
(evaluation). It usually makes training faster and more stable.

Run:
    python 04_batchnorm.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import evaluate, get_device, get_image_loaders, set_seed, train

set_seed(0)

# --- 1. What BatchNorm does to the numbers ------------------------------------
x = torch.randn(32, 4, 8, 8) * 5 + 10          # 32 images, 4 channels, mean ~10, std ~5
bn = nn.BatchNorm2d(4)
bn.train()
y = bn(x)
print("Before BN: mean %.2f, std %.2f" % (x.mean(), x.std()))
print("After  BN: mean %.2f, std %.2f" % (y.mean(), y.std()))
print("Learnable scale (weight):", bn.weight.data.tolist())
print("Learnable shift (bias)  :", bn.bias.data.tolist())
print("Running mean (used in eval mode):", [round(v, 2) for v in bn.running_mean.tolist()])

bn.eval()
print("Eval mode uses running stats, so a single image works too:", tuple(bn(x[:1]).shape))


# --- 2. Same small CNN with and without BatchNorm -----------------------------
def small_cnn(use_bn: bool):
    def block(cin, cout):
        layers = [nn.Conv2d(cin, cout, 3, padding=1)]
        if use_bn:
            layers.append(nn.BatchNorm2d(cout))      # Conv -> BN -> ReLU is the usual order
        layers += [nn.ReLU(), nn.MaxPool2d(2)]
        return layers

    return nn.Sequential(
        *block(3, 16), *block(16, 32), *block(32, 64),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2),
    )


device = get_device()
train_loader, val_loader, _ = get_image_loaders(image_size=64)
loss_fn = nn.CrossEntropyLoss()
for use_bn in (False, True):
    set_seed(0)
    model = small_cnn(use_bn).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    print(f"\n--- CNN {'WITH' if use_bn else 'WITHOUT'} BatchNorm ---")
    train(model, opt, loss_fn, train_loader, val_loader, epochs=6, device=device)
