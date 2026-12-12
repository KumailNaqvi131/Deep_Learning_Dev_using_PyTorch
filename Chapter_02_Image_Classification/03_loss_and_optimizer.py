"""
Chapter 2 — Image Classification with PyTorch
Topic 3: Loss functions and optimizers

Book sections: "Loss Functions", "Optimizing"

  * The loss function scores how wrong a prediction is.
  * The optimizer uses the gradients of that loss to adjust the weights.
  * The learning rate decides how big each step is.

Run:
    python 03_loss_and_optimizer.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)
torch.manual_seed(0)

# --- 1. Common loss functions ------------------------------------------------
# Regression (predict a number)      -> MSELoss
# Classification (predict a class)   -> CrossEntropyLoss
mse = nn.MSELoss()
print("MSELoss(pred=2.5, target=3.0) =", mse(torch.tensor([2.5]), torch.tensor([3.0])).item())

ce = nn.CrossEntropyLoss()
target = torch.tensor([1])                         # true class = 1 ("fish")
confident_right = torch.tensor([[-2.0, 3.0]])      # big score for class 1
unsure = torch.tensor([[0.1, 0.1]])
confident_wrong = torch.tensor([[3.0, -2.0]])
print("\nCrossEntropyLoss when the true class is 1:")
print("  confident & right:", round(ce(confident_right, target).item(), 4))
print("  unsure           :", round(ce(unsure, target).item(), 4))
print("  confident & wrong:", round(ce(confident_wrong, target).item(), 4))

# CrossEntropyLoss = log_softmax + negative log likelihood
manual = F.nll_loss(F.log_softmax(confident_right, dim=1), target)
print("  same as nll_loss(log_softmax(x)):", round(manual.item(), 4))

# --- 2. Optimizers on a simple "loss landscape" -------------------------------
# Minimise f(x, y) = x^2 + 10*y^2 (a long, narrow valley), starting from (-4, 2).
def landscape(p):
    return p[0] ** 2 + 10 * p[1] ** 2


def run(optimizer_cls, steps=50, **kwargs):
    p = torch.tensor([-4.0, 2.0], requires_grad=True)
    opt = optimizer_cls([p], **kwargs)
    path = [p.detach().clone()]
    for _ in range(steps):
        opt.zero_grad()
        loss = landscape(p)
        loss.backward()
        opt.step()
        path.append(p.detach().clone())
    return torch.stack(path), landscape(p).item()


results = {
    "SGD lr=0.01 (too small)": run(torch.optim.SGD, lr=0.01),
    "SGD lr=0.09": run(torch.optim.SGD, lr=0.09),
    "SGD lr=0.11 (too big!)": run(torch.optim.SGD, lr=0.11),
    "SGD + momentum": run(torch.optim.SGD, lr=0.01, momentum=0.9),
    "Adam lr=0.3": run(torch.optim.Adam, lr=0.3),
}
print("\nFinal loss after 50 steps (lower is better; minimum is 0):")
for name, (_, final) in results.items():
    print(f"  {name:25s} {final:12.4f}")

# --- 3. Plot the paths (optional) ---------------------------------------------
plt = try_import_matplotlib()
if plt:
    xs = torch.linspace(-5, 5, 100)
    ys = torch.linspace(-3, 3, 100)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    plt.figure(figsize=(8, 5))
    plt.contour(X, Y, X ** 2 + 10 * Y ** 2, levels=30, cmap="Greys", alpha=0.5)
    for name, (path, _) in results.items():
        if "too big" in name:
            continue
        plt.plot(path[:, 0], path[:, 1], marker=".", label=name)
    plt.legend()
    plt.title("Optimizers walking down the loss landscape")
    plt.savefig(OUT / "optimizer_paths.png", dpi=100)
    print("\nSaved plot ->", OUT / "optimizer_paths.png")
