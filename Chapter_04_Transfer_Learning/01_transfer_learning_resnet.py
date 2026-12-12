"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 1: Transfer learning with ResNet-50

Book section: "Transfer Learning with ResNet"

Idea: a ResNet trained on 1.2 million ImageNet photos already knows edges,
textures and shapes. We keep that knowledge (freeze it) and only train a new
final layer for OUR classes. This works with very little data.

Run:
    python 01_transfer_learning_resnet.py                  # downloads ResNet-50 weights once (~100 MB)
    python 01_transfer_learning_resnet.py --arch resnet18  # smaller and faster
    python 01_transfer_learning_resnet.py --no-pretrained  # offline: random weights
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import (count_parameters, evaluate, get_device, get_image_loaders,
                    outputs_dir, set_seed, train)
from transfer_utils import imagenet_transforms, load_resnet

OUT = outputs_dir(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--arch", default="resnet50", choices=["resnet18", "resnet34", "resnet50"])
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--no-pretrained", action="store_true")
parser.add_argument("--data", type=str, default=None)
args = parser.parse_args()

set_seed(0)
device = get_device()

# --- 1. Load the pretrained model ---------------------------------------------
transfer_model, is_pretrained = load_resnet(args.arch, pretrained=not args.no_pretrained)
print(f"Loaded {args.arch} (pretrained={is_pretrained})")
print("Original final layer:", transfer_model.fc, "-> 1000 ImageNet classes")

# --- 2. Freeze the pretrained layers (but leave BatchNorm trainable) ---------
for name, param in transfer_model.named_parameters():
    if "bn" not in name:
        param.requires_grad = False

# --- 3. Replace the classifier with one for our 2 classes ----------------------
transfer_model.fc = nn.Sequential(
    nn.Linear(transfer_model.fc.in_features, 500),
    nn.ReLU(),
    nn.Dropout(),
    nn.Linear(500, 2),
)
print("New final layer:", transfer_model.fc)
print(f"Total parameters    : {count_parameters(transfer_model):,}")
print(f"Trainable parameters: {count_parameters(transfer_model, trainable_only=True):,}"
      "  <- only these get updated")

# --- 4. Train: pretrained models expect 224x224 ImageNet-normalised images ----
transfer_model.to(device)
train_loader, val_loader, test_loader = get_image_loaders(
    args.data, batch_size=32,
    train_transforms=imagenet_transforms(224, augment=True),
    eval_transforms=imagenet_transforms(224))

# Only give the optimizer the parameters that should be trained
optimizer = torch.optim.Adam(
    [p for p in transfer_model.parameters() if p.requires_grad], lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
train(transfer_model, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)

_, test_acc = evaluate(transfer_model, loss_fn, test_loader, device)
print(f"\nTest accuracy after only {args.epochs} epochs: {test_acc:.2%}")
torch.save(transfer_model.state_dict(), OUT / f"transfer_{args.arch}.pth")
print("Saved ->", OUT / f"transfer_{args.arch}.pth")
