"""
Chapter 8 — PyTorch in Production
Topic 1: Train the model we are going to deploy, and save it

Book sections: "Model Serving", "Setting Up the Model Parameters"

Produces outputs/catfish_model.pth, which every other script in this
chapter (Flask service, Docker, TorchScript) loads.

Run:
    python 01_train_and_save_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from catfish_model import DEFAULT_MODEL_PATH, CATfishModel, img_transforms, load_model
from common import evaluate, get_device, get_image_loaders, set_seed, train

set_seed(0)
device = get_device()

try:
    model = CATfishModel(pretrained_backbone=True)
except Exception:
    print("[warn] could not download pretrained weights; training from scratch")
    model = CATfishModel(pretrained_backbone=False)
model.to(device)

train_loader, val_loader, test_loader = get_image_loaders(
    batch_size=32, train_transforms=img_transforms, eval_transforms=img_transforms)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()
train(model, optimizer, loss_fn, train_loader, val_loader, epochs=2, device=device)
print(f"Test accuracy: {evaluate(model, loss_fn, test_loader, device)[1]:.2%}")

# Save the weights only, on the CPU, so the file loads anywhere
DEFAULT_MODEL_PATH.parent.mkdir(exist_ok=True)
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, DEFAULT_MODEL_PATH)
print(f"Saved -> {DEFAULT_MODEL_PATH}  ({DEFAULT_MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

# Sanity check: reload exactly the way the server will
reloaded = load_model(str(DEFAULT_MODEL_PATH))
print("Reloaded OK, in eval mode:", not reloaded.training)
