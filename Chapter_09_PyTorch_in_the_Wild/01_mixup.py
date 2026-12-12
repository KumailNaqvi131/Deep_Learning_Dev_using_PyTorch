"""
Chapter 9 — PyTorch in the Wild
Topic 1: mixup (blending images AND labels)

Book sections: "Data Augmentation: Mixed and Smoothed", "mixup"

    lam ~ Beta(alpha, alpha)
    mixed_x = lam * x_i + (1 - lam) * x_j
    loss    = lam * loss(pred, y_i) + (1 - lam) * loss(pred, y_j)

The model is trained on "60% cat + 40% fish" images, which makes it less
over-confident and more robust.

Run:
    python 01_mixup.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from common import (IMAGENET_MEAN, IMAGENET_STD, draw_cat, draw_fish, evaluate,
                    get_device, get_image_loaders, outputs_dir, set_seed)

OUT = outputs_dir(__file__)
set_seed(0)
device = get_device()

# --- 1. What a mixed image looks like (book Figure 9-2) ---------------------
rng = random.Random(0)
cat, fish = draw_cat(rng), draw_fish(rng)
row = Image.new("RGB", (128 * 5, 128))
for i, lam in enumerate([1.0, 0.75, 0.5, 0.25, 0.0]):
    row.paste(Image.blend(fish, cat, lam), (128 * i, 0))     # lam * cat + (1-lam) * fish
row.save(OUT / "mixup_examples.png")
print("Saved cat->fish blends (lam = 1, .75, .5, .25, 0) ->", OUT / "mixup_examples.png")

# Beta(alpha, alpha) with small alpha mostly gives values near 0 or 1
beta = torch.distributions.Beta(0.4, 0.4)
print("10 samples from Beta(0.4, 0.4):", [round(v, 2) for v in beta.sample((10,)).tolist()])


# --- 2. The mixup training loop (corrected version of the book's code) -----
def train_mixup(model, optimizer, loss_fn, train_loader, val_loader, epochs, device, alpha=0.4):
    dist = torch.distributions.Beta(alpha, alpha)
    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            # Mix each image with another one from the SAME batch (shuffled)
            shuffle = torch.randperm(inputs.size(0), device=device)
            inputs_mix, targets_mix = inputs[shuffle], targets[shuffle]
            lam = dist.sample((inputs.size(0),)).to(device)
            lam = torch.max(lam, 1 - lam)        # fast.ai trick: the original image dominates
            lam_img = lam[:, None, None, None]   # [B] -> [B,1,1,1] to broadcast over C,H,W
            mixed = lam_img * inputs + (1 - lam_img) * inputs_mix

            optimizer.zero_grad()
            output = model(mixed)
            # loss_fn must return one loss PER sample (reduction="none")
            loss = (lam * loss_fn(output, targets) + (1 - lam) * loss_fn(output, targets_mix)).mean()
            loss.backward()
            optimizer.step()
        val_loss, val_acc = evaluate(model, nn.CrossEntropyLoss(), val_loader, device)
        print(f"  epoch {epoch}: val loss {val_loss:.3f}, val acc {val_acc:.2%}")


def small_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2))


aug = transforms.Compose([transforms.Resize((64, 64)), transforms.RandomHorizontalFlip(),
                          transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
train_loader, val_loader, test_loader = get_image_loaders(image_size=64, train_transforms=aug)
model = small_cnn().to(device)
print("\nTraining with mixup:")
train_mixup(model, torch.optim.Adam(model.parameters(), lr=2e-3),
            nn.CrossEntropyLoss(reduction="none"), train_loader, val_loader, epochs=8, device=device)
print(f"Test accuracy: {evaluate(model, nn.CrossEntropyLoss(), test_loader, device)[1]:.2%}")
print("\nmixup works on ANY tensors (text embeddings, spectrograms...), not just images.")
