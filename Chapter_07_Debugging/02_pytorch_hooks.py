"""
Chapter 7 — Debugging PyTorch Models
Topic 2: PyTorch hooks (peek inside a model while it runs)

Book sections: "PyTorch Hooks", "Plotting Mean and Standard Deviation"

A hook is a function PyTorch calls automatically when data flows through a
layer:
  * register_forward_hook(fn)      -> fn(module, input, output) after forward
  * register_full_backward_hook(fn)-> fn(module, grad_input, grad_output)
Each call returns a handle. Call handle.remove() when you're done!

Run:
    python 02_pytorch_hooks.py
"""

import torch
import torch.nn as nn
from torchvision import models

torch.manual_seed(0)
model = nn.Sequential(
    nn.Linear(10, 20), nn.ReLU(),
    nn.Linear(20, 20), nn.ReLU(),
    nn.Linear(20, 2),
)


# --- 1. A forward hook that prints shapes -------------------------------------
def print_hook(module, inputs, output):
    print(f"  {module.__class__.__name__:6s} in {tuple(inputs[0].shape)} -> out {tuple(output.shape)}")


handles = [layer.register_forward_hook(print_hook) for layer in model]
print("Forward pass with print hooks:")
model(torch.randn(4, 10))
for h in handles:
    h.remove()                              # hooks stay attached until removed
print("Hooks removed; this pass prints nothing:")
model(torch.randn(4, 10))


# --- 2. Activation statistics: mean and std of each layer's output ---------
# Healthy networks keep activations in a sensible range. Means drifting
# far from 0 or std collapsing to 0 (dead ReLUs) signal trouble.
stats = {}


def make_stats_hook(name):
    def hook(module, inputs, output):
        stats[name] = (output.mean().item(), output.std().item())
    return hook


resnet = models.resnet18(weights=None).eval()
handles = [m.register_forward_hook(make_stats_hook(n))
           for n, m in resnet.named_children() if n.startswith("layer")]
with torch.no_grad():
    resnet(torch.randn(8, 3, 224, 224))
print("\nResNet-18 activation stats per block:")
for name, (mean, std) in stats.items():
    print(f"  {name:7s} mean {mean:+.3f}  std {std:.3f}")
for h in handles:
    h.remove()


# --- 3. A backward hook: look at gradients flowing through each layer -------
def grad_hook(module, grad_input, grad_output):
    print(f"  {module.__class__.__name__:6s} |grad_output| = {grad_output[0].norm():.4f}")


handles = [m.register_full_backward_hook(grad_hook) for m in model if isinstance(m, nn.Linear)]
print("\nBackward pass (gradients flow from the last layer to the first):")
out = model(torch.randn(4, 10))
nn.functional.cross_entropy(out, torch.tensor([0, 1, 0, 1])).backward()
for h in handles:
    h.remove()

# --- 4. Tensor hooks: modify a gradient on the fly (e.g. gradient clipping) --
w = torch.randn(3, requires_grad=True)
w.register_hook(lambda g: g.clamp(-0.1, 0.1))      # clip this tensor's gradient
(w * 100).sum().backward()
print("\nTensor hook clipped gradient:", w.grad.tolist(), "(would be 100s)")

# --- 5. Sending the stats to TensorBoard (book's send_stats), optional ------
try:
    from torch.utils.tensorboard import SummaryWriter
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import outputs_dir
    writer = SummaryWriter(str(outputs_dir(__file__) / "runs" / "hooks"))

    def send_stats(i, module, inputs, output):
        writer.add_scalar(f"{i} mean", output.data.mean().item())
        writer.add_scalar(f"{i} stddev", output.data.std().item())

    from functools import partial
    handles = [m.register_forward_hook(partial(send_stats, i)) for i, m in enumerate(model)]
    for _ in range(10):
        model(torch.randn(4, 10))
    for h in handles:
        h.remove()
    writer.close()
    print("\nSent mean/std stats to TensorBoard (outputs/runs/hooks).")
except ImportError:
    print("\n(tensorboard not installed: skipped the send_stats demo)")
