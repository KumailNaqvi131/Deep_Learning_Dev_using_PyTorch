"""
Chapter 2 — Image Classification with PyTorch
Topic 4: The training loop, on the GPU ("Putting It All Together")

Book sections: "Training", "Making It Work on the GPU", "Putting It All Together"

The training loop in 5 lines (inside `for batch in train_loader:`):
    optimizer.zero_grad()           # forget the previous gradients
    output = model(inputs)          # forward pass
    loss = loss_fn(output, target)  # how wrong?
    loss.backward()                 # gradients for every weight
    optimizer.step()                # nudge weights downhill

Run:
    python 04_training_loop.py              # 10 epochs
    python 04_training_loop.py --epochs 20
    python 04_training_loop.py --data /path/to/your/imagefolder
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.optim as optim

from common import get_device, get_image_loaders, outputs_dir, set_seed
from simplenet import SimpleNet       # same network as 02_simple_network.py

OUT = outputs_dir(__file__)


def train(model, optimizer, loss_fn, train_loader, val_loader, epochs=20, device="cpu"):
    """The book's train() function, written out in full."""
    for epoch in range(1, epochs + 1):
        # ---------------- training ----------------
        training_loss = 0.0
        model.train()                              # training mode
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)   # move batch to GPU
            optimizer.zero_grad()
            output = model(inputs)
            loss = loss_fn(output, targets)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * inputs.size(0)
        training_loss /= len(train_loader.dataset)

        # ---------------- validation ----------------
        model.eval()                               # evaluation mode
        valid_loss, num_correct, num_examples = 0.0, 0, 0
        with torch.no_grad():                      # no gradients needed -> faster
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                output = model(inputs)
                valid_loss += loss_fn(output, targets).item() * inputs.size(0)
                correct = torch.eq(output.argmax(dim=1), targets)
                num_correct += correct.sum().item()
                num_examples += correct.shape[0]
        valid_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch:2d}, Training Loss: {training_loss:.2f}, "
              f"Validation Loss: {valid_loss:.2f}, accuracy = {num_correct / num_examples:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--data", type=str, default=None, help="optional ImageFolder root")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    print("Training on:", device)

    train_loader, val_loader, test_loader = get_image_loaders(args.data, image_size=64)

    simplenet = SimpleNet().to(device)            # move the model's weights to the GPU
    optimizer = optim.Adam(simplenet.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    train(simplenet, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)

    # Final, one-off check on data the model has never seen:
    simplenet.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            preds = simplenet(inputs.to(device)).argmax(dim=1).cpu()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    print(f"\nTest accuracy: {correct / total:.2%}")

    # Save the learned weights (see 05_predict_and_save_load.py)
    torch.save(simplenet.state_dict(), OUT / "simplenet.pth")
    print("Saved weights ->", OUT / "simplenet.pth")
