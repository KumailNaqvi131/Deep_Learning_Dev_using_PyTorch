"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 3: Differential learning rates (fine-tuning deeper layers gently)

Book section: "Differential Learning Rates"

The new classifier gets the full learning rate. The pretrained layers just
before it (layer4, layer3) are unfrozen but get smaller learning rates
(lr/3 and lr/9), because they are already good and only need small nudges.

Run:
    python 03_differential_learning_rates.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import count_parameters, evaluate, get_device, get_image_loaders, set_seed, train
from transfer_utils import build_transfer_model, imagenet_transforms

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default="resnet18")
parser.add_argument("--lr", type=float, default=1e-3, help="the LR you found with find_lr")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--no-pretrained", action="store_true")
args = parser.parse_args()

set_seed(0)
device = get_device()
found_lr = args.lr
transfer_model = build_transfer_model(args.arch, pretrained=not args.no_pretrained).to(device)
train_loader, val_loader, test_loader = get_image_loaders(
    batch_size=32, train_transforms=imagenet_transforms(224, augment=True),
    eval_transforms=imagenet_transforms(224))
loss_fn = nn.CrossEntropyLoss()

# --- Step 1: train only the new head (everything else frozen) -----------------
print("Step 1: train the new classifier only")
print(f"  trainable params: {count_parameters(transfer_model, trainable_only=True):,}")
head_optimizer = torch.optim.Adam(transfer_model.fc.parameters(), lr=found_lr)
train(transfer_model, head_optimizer, loss_fn, train_loader, val_loader, args.epochs, device)

# --- Step 2: unfreeze layer3 + layer4 ----------------------------------------
unfreeze_layers = [transfer_model.layer3, transfer_model.layer4]
for layer in unfreeze_layers:
    for param in layer.parameters():
        param.requires_grad = True
print(f"\nStep 2: unfroze layer3 + layer4 -> trainable params: "
      f"{count_parameters(transfer_model, trainable_only=True):,}")

# --- Step 3: one optimizer, several parameter groups with their own LRs ------
optimizer = torch.optim.Adam([
    {"params": transfer_model.layer4.parameters(), "lr": found_lr / 3},
    {"params": transfer_model.layer3.parameters(), "lr": found_lr / 9},
    {"params": transfer_model.fc.parameters()},          # uses the default lr below
], lr=found_lr)

for i, group in enumerate(optimizer.param_groups):
    n = sum(p.numel() for p in group["params"])
    print(f"  param group {i}: lr = {group['lr']:.2e}  ({n:,} params)")

print("\nStep 3: fine-tune with differential learning rates")
train(transfer_model, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)
print(f"\nTest accuracy: {evaluate(transfer_model, loss_fn, test_loader, device)[1]:.2%}")
