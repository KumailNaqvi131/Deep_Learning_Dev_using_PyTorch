"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 7: Ensembles (averaging the predictions of several models)

Book section: "Ensembles"

    predictions = [model(input) for model in models]
    avg_prediction = torch.stack(predictions).mean(0).argmax()

Different models make different mistakes, so their average is often more
accurate than any single one of them.

Run:
    python 07_ensembles.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import accuracy, get_device, get_image_loaders, set_seed, train
from transfer_utils import build_transfer_model, imagenet_transforms

device = get_device()
SIZE = 128
train_loader, val_loader, test_loader = get_image_loaders(
    batch_size=32, train_transforms=imagenet_transforms(SIZE, augment=True),
    eval_transforms=imagenet_transforms(SIZE))
loss_fn = nn.CrossEntropyLoss()

# --- 1. Train a few different models ------------------------------------------
models = []
for i, arch in enumerate(["resnet18", "resnet34", "resnet18"]):
    set_seed(i)                         # different seed -> different model
    m = build_transfer_model(arch).to(device)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    print(f"\n--- model {i}: {arch} (seed {i}) ---")
    train(m, opt, loss_fn, train_loader, val_loader, epochs=1, device=device)
    models.append(m.eval())

# --- 2. Evaluate each model alone, then the ensemble --------------------------
print("\nTest accuracy:")
for i, m in enumerate(models):
    print(f"  model {i}: {accuracy(m, test_loader, device):.2%}")


@torch.no_grad()
def ensemble_predict(models, inputs):
    # Average the PROBABILITIES of every model, then pick the best class
    probs = [torch.softmax(m(inputs), dim=1) for m in models]   # list of [B, 2]
    return torch.stack(probs).mean(0).argmax(dim=1)             # [n_models, B, 2] -> [B]


correct = total = 0
for inputs, targets in test_loader:
    preds = ensemble_predict(models, inputs.to(device)).cpu()
    correct += (preds == targets).sum().item()
    total += targets.size(0)
print(f"  ENSEMBLE: {correct / total:.2%}")
