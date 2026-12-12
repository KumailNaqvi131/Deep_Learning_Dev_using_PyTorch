"""
The generic training loop from Chapter 2 ("Putting It All Together").

It is model-independent: any nn.Module, optimizer and loss function can be
plugged in. Chapter 2's `04_training_loop.py` writes this out step by step;
later chapters simply import it from here.
"""

import torch


@torch.no_grad()
def evaluate(model, loss_fn, loader, device):
    """Return (average loss, accuracy) of `model` on `loader`."""
    model.eval()                         # turn off dropout / use BatchNorm running stats
    total_loss, correct, seen = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        output = model(inputs)
        total_loss += loss_fn(output, targets).item() * inputs.size(0)
        correct += (output.argmax(dim=1) == targets).sum().item()
        seen += inputs.size(0)
    return total_loss / seen, correct / seen


def accuracy(model, loader, device) -> float:
    """Just the accuracy part of `evaluate`."""
    return evaluate(model, torch.nn.CrossEntropyLoss(), loader, device)[1]


def train(model, optimizer, loss_fn, train_loader, val_loader,
          epochs: int = 5, device="cpu", verbose: bool = True):
    """Train `model` and print train loss / val loss / val accuracy each epoch.

    Returns a history dict so you can plot curves afterwards.
    """
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        # ---- training pass -------------------------------------------------
        model.train()
        running_loss, seen = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()              # 1. clear old gradients
            output = model(inputs)             # 2. forward pass
            loss = loss_fn(output, targets)    # 3. how wrong are we?
            loss.backward()                    # 4. compute gradients
            optimizer.step()                   # 5. update weights
            running_loss += loss.item() * inputs.size(0)
            seen += inputs.size(0)
        train_loss = running_loss / seen

        # ---- validation pass ----------------------------------------------
        val_loss, val_acc = evaluate(model, loss_fn, val_loader, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if verbose:
            print(f"Epoch {epoch:2d} | train loss {train_loss:.3f} | "
                  f"val loss {val_loss:.3f} | val acc {val_acc:.2%}")
    return history
