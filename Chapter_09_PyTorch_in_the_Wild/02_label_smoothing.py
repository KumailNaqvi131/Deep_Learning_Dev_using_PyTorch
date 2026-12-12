"""
Chapter 9 — PyTorch in the Wild
Topic 2: Label smoothing

Book section: "Label Smoothing"

Instead of training towards [0, 1] (100% sure), train towards
[eps/K, 1 - eps + eps/K]. The model is never pushed to infinite confidence,
which reduces overfitting and gives better-calibrated probabilities.

Run:
    python 02_label_smoothing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import get_device, get_image_loaders, set_seed, train


class LabelSmoothingCrossEntropyLoss(nn.Module):
    """The book's custom loss: a custom loss is just another nn.Module."""

    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, output, target):
        num_classes = output.size()[-1]
        log_preds = F.log_softmax(output, dim=-1)
        loss = (-log_preds.sum(dim=-1)).mean()          # pull towards ALL classes equally
        nll = F.nll_loss(log_preds, target)             # normal cross-entropy
        return self.epsilon * loss / num_classes + (1 - self.epsilon) * nll


# --- 1. Same as PyTorch's built-in option --------------------------------------
torch.manual_seed(0)
logits, target = torch.randn(8, 5), torch.randint(0, 5, (8,))
ours = LabelSmoothingCrossEntropyLoss(0.1)(logits, target)
builtin = nn.CrossEntropyLoss(label_smoothing=0.1)(logits, target)
print(f"custom: {ours:.6f}   nn.CrossEntropyLoss(label_smoothing=0.1): {builtin:.6f}")

# --- 2. The smoothed targets ---------------------------------------------------
eps, K = 0.1, 2
print(f"\nWith eps={eps} and {K} classes, the target for 'fish' becomes "
      f"[{eps / K:.2f}, {1 - eps + eps / K:.2f}] instead of [0, 1]")

# --- 3. Effect on confidence ---------------------------------------------------
device = get_device()
train_loader, val_loader, _ = get_image_loaders(image_size=64)


def make_model():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))


for name, loss_fn in [("plain cross-entropy", nn.CrossEntropyLoss()),
                      ("label smoothing 0.1", LabelSmoothingCrossEntropyLoss(0.1))]:
    set_seed(0)
    model = make_model().to(device)
    print(f"\n--- {name} ---")
    train(model, torch.optim.Adam(model.parameters(), lr=3e-3), loss_fn,
          train_loader, val_loader, epochs=6, device=device, verbose=False)
    model.eval()
    with torch.no_grad():
        conf = torch.cat([model(x.to(device)).softmax(1).max(1).values for x, _ in val_loader])
    print(f"average confidence on validation images: {conf.mean():.3f} (max {conf.max():.3f})")
