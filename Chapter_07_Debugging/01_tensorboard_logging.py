"""
Chapter 7 — Debugging PyTorch Models
Topic 1: TensorBoard (watch training as it happens)

Book sections: "TensorBoard", "Sending Data to TensorBoard",
               "Visualizing ResNet" (add_graph)

Run:
    pip install tensorboard            # if you don't have it
    python 01_tensorboard_logging.py
    tensorboard --logdir outputs/runs  # then open http://localhost:6006
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torchvision

from common import evaluate, get_device, get_image_loaders, outputs_dir, set_seed

OUT = outputs_dir(__file__)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    sys.exit("TensorBoard is not installed. Run:  pip install tensorboard")

set_seed(0)
device = get_device()
writer = SummaryWriter(log_dir=str(OUT / "runs" / "cats_fish_cnn"))

# --- 1. The simplest possible example (from the book) ---------------------------
import random
for step in range(100):
    writer.add_scalar("example/random_walk", random.random() + step * 0.01, step)

# --- 2. A real model and data ---------------------------------------------------
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 2),
).to(device)
train_loader, val_loader, _ = get_image_loaders(image_size=64)
images, _ = next(iter(train_loader))

# The model graph -> "Graphs" tab
writer.add_graph(model, images[:4].to(device))
# Some input images -> "Images" tab
writer.add_image("input_batch", torchvision.utils.make_grid(images[:16], normalize=True))

# --- 3. The training loop, now logging to TensorBoard ---------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
step = 0
for epoch in range(1, 6):
    model.train()
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()
        writer.add_scalar("loss/train_batch", loss.item(), step)    # -> "Scalars" tab
        step += 1
    val_loss, val_acc = evaluate(model, loss_fn, val_loader, device)
    writer.add_scalar("loss/val", val_loss, epoch)
    writer.add_scalar("accuracy/val", val_acc, epoch)
    # Weight distributions -> "Histograms" / "Distributions" tabs
    for name, param in model.named_parameters():
        writer.add_histogram(f"weights/{name}", param, epoch)
    print(f"epoch {epoch}: val loss {val_loss:.3f}, val acc {val_acc:.2%}")

writer.close()
print(f"\nLogs written to {OUT / 'runs'}")
print(f"View them with:  tensorboard --logdir {OUT / 'runs'}")
