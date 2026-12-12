"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 2: Finding a good learning rate (the LR range test)

Book section: "Finding That Learning Rate"

Method (Leslie Smith / fast.ai):
  1. Start with a tiny learning rate (1e-8).
  2. After every batch, multiply the LR by a constant so it reaches 10 by the
     end of one epoch.
  3. Record the loss. Stop if it explodes (> 4x the best loss).
  4. Plot loss vs log10(LR). Pick an LR where the loss is still falling
     steeply, about one order of magnitude BEFORE the minimum.

Run:
    python 02_find_learning_rate.py              # resnet18, quick
    python 02_find_learning_rate.py --arch resnet50
"""

import argparse
import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import get_device, get_image_loaders, outputs_dir, set_seed, try_import_matplotlib
from transfer_utils import build_transfer_model, imagenet_transforms

OUT = outputs_dir(__file__)


def find_lr(model, loss_fn, optimizer, train_loader, device,
            init_value=1e-8, final_value=10.0, beta=0.98):
    """The book's find_lr(), fixed to use a device and with fast.ai-style smoothing."""
    number_in_epoch = len(train_loader) - 1
    update_step = (final_value / init_value) ** (1 / number_in_epoch)
    lr = init_value
    optimizer.param_groups[0]["lr"] = lr
    best_loss, avg_loss = 0.0, 0.0
    losses, log_lrs = [], []
    model.train()
    for batch_num, (inputs, labels) in enumerate(train_loader, start=1):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), labels)

        # Exponentially smoothed loss gives a less spiky curve
        avg_loss = beta * avg_loss + (1 - beta) * loss.item()
        smoothed = avg_loss / (1 - beta ** batch_num)

        # Crash out if the loss explodes
        if batch_num > 1 and smoothed > 4 * best_loss:
            break
        if smoothed < best_loss or batch_num == 1:
            best_loss = smoothed

        losses.append(smoothed)
        log_lrs.append(math.log10(lr))

        loss.backward()
        optimizer.step()

        lr *= update_step
        optimizer.param_groups[0]["lr"] = lr
    # Skip the very first and last few points: they carry little information
    return log_lrs[10:-5], losses[10:-5]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(0)
    device = get_device()
    model = build_transfer_model(args.arch, pretrained=not args.no_pretrained).to(device)

    # Small batches -> more steps per epoch -> a more detailed curve
    train_loader, _, _ = get_image_loaders(batch_size=4, train_transforms=imagenet_transforms(224))
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad])
    loss_fn = nn.CrossEntropyLoss()

    # find_lr TRAINS the model, so run it on a copy and keep the original fresh
    # (or save/reload the state_dict before real training, as the book says).
    start_state = copy.deepcopy(model.state_dict())
    logs, losses = find_lr(model, loss_fn, optimizer, train_loader, device)
    model.load_state_dict(start_state)

    # A simple automatic suggestion: the steepest downward slope
    slopes = [(losses[i + 1] - losses[i]) / (logs[i + 1] - logs[i]) for i in range(len(logs) - 1)]
    steepest = min(range(len(slopes)), key=slopes.__getitem__)
    suggested = 10 ** logs[steepest]
    min_idx = min(range(len(losses)), key=losses.__getitem__)
    print(f"Tested {len(logs)} learning rates from {10 ** logs[0]:.1e} to {10 ** logs[-1]:.1e}")
    print(f"Lowest loss at lr = {10 ** logs[min_idx]:.1e}")
    print(f"Suggested lr (steepest descent) = {suggested:.1e}")

    plt = try_import_matplotlib()
    if plt:
        plt.figure(figsize=(7, 4))
        plt.plot(logs, losses)
        plt.axvline(math.log10(suggested), color="red", linestyle="--", label=f"suggested {suggested:.0e}")
        plt.xlabel("log10(learning rate)")
        plt.ylabel("smoothed loss")
        plt.title("Learning rate finder")
        plt.legend()
        plt.savefig(OUT / "lr_finder.png", dpi=100)
        print("Plot saved ->", OUT / "lr_finder.png")
