"""
Chapter 1 — Getting Started with PyTorch
Topic 5 (bonus): Autograd — how PyTorch computes gradients for you

The book introduces gradients in Chapter 2 ("Optimizing"), but it helps to
see them on a tiny example first. Every `loss.backward()` call in this repo
relies on exactly this mechanism.

Run:
    python 05_autograd_basics.py
"""

import torch

# --- 1. A tensor that tracks gradients -----------------------------------------
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1          # y = x^2 + 2x + 1

y.backward()                    # compute dy/dx
print("y  =", y.item())
print("dy/dx at x=3 should be 2*3 + 2 = 8 ->", x.grad.item())

# --- 2. Gradient descent by hand -----------------------------------------------
# Find the w that minimises (w - 5)^2. The answer is obviously 5.
w = torch.tensor(0.0, requires_grad=True)
learning_rate = 0.1
for step in range(30):
    loss = (w - 5) ** 2
    loss.backward()                         # fills w.grad
    with torch.no_grad():                   # don't track the update itself
        w -= learning_rate * w.grad         # step downhill
    w.grad.zero_()                          # reset for the next step
    if step % 5 == 0:
        print(f"step {step:2d}  w = {w.item():.4f}  loss = {loss.item():.4f}")
print("final w:", round(w.item(), 4), "(target 5)")

# --- 3. The same thing with an optimizer (what real training code uses) --------
w = torch.tensor(0.0, requires_grad=True)
optimizer = torch.optim.SGD([w], lr=0.1)
for _ in range(30):
    optimizer.zero_grad()
    loss = (w - 5) ** 2
    loss.backward()
    optimizer.step()
print("with torch.optim.SGD, final w:", round(w.item(), 4))
