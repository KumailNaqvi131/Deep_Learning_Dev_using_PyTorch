"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 6: Start small and get bigger (progressive resizing)

Book section: "Start Small and Get Bigger!"

Train the SAME model on 64x64 images first, then keep training it on
128x128, then on 224x224. Small images make the early epochs fast, and the
model learns the overall structure before the fine detail.

Run:
    python 06_start_small_get_bigger.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import evaluate, get_device, get_image_loaders, set_seed, train
from transfer_utils import build_transfer_model, imagenet_transforms

set_seed(0)
device = get_device()
model = build_transfer_model("resnet18").to(device)   # ResNets accept any image size
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for size in (64, 128, 224):
    train_loader, val_loader, test_loader = get_image_loaders(
        batch_size=32,
        train_transforms=imagenet_transforms(size, augment=True),
        eval_transforms=imagenet_transforms(size))
    print(f"\n=== Training at {size}x{size} (weights carried over) ===")
    t0 = time.perf_counter()
    train(model, optimizer, loss_fn, train_loader, val_loader, epochs=1, device=device)
    print(f"    took {time.perf_counter() - t0:.1f}s")

print(f"\nFinal test accuracy at 224px: {evaluate(model, loss_fn, test_loader, device)[1]:.2%}")
print("Tip: the same idea applies to architectures. Try ideas on ResNet-18 first, "
      "then move to ResNet-50/101.")
