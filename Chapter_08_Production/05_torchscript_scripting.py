"""
Chapter 8 — PyTorch in Production
Topic 5: TorchScript scripting, plus torch.export (the modern successor)

Book sections: "Scripting", "TorchScript Limitations"

torch.jit.script COMPILES the Python source code, so if/else and loops are
kept. It understands a subset of Python and needs type hints for anything
that isn't a Tensor.

Note: TorchScript is in maintenance mode. New projects should use
torch.export (section 4), which is shown alongside it here.

Run:
    python 05_torchscript_scripting.py
"""

from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)


# --- 1. Scripting keeps control flow ----------------------------------------
@torch.jit.script
def example(x, y):
    if x.min() > y.min():
        r = x
    else:
        r = y
    return r


print("Scripted, case 1:", example(torch.ones(2), torch.zeros(2)))
print("Scripted, case 2:", example(torch.zeros(2), torch.ones(2)), " <- correct both ways")
print("TorchScript code:\n", example.code)


# --- 2. Type annotations (TorchScript assumes Tensor unless told otherwise) ---
@torch.jit.script
def scale_all(xs: List[torch.Tensor], factor: float = 2.0, offset: Optional[float] = None):
    out: List[torch.Tensor] = []
    for x in xs:
        y = x * factor
        if offset is not None:
            y = y + offset
        out.append(y)
    return out


print("List[Tensor] / float / Optional[float]:", scale_all([torch.ones(2), torch.zeros(1)], 3.0, 1.0))


# --- 3. Scripting a whole nn.Module with control flow ----------------------
class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.small = nn.Linear(4, 2)
        self.big = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        if x.abs().mean() > 1.0:            # route "hard" inputs to the bigger net
            return self.big(x)
        return self.small(x)


scripted = torch.jit.script(Gate())
scripted.save(str(OUT / "gate_scripted.pt"))
reloaded = torch.jit.load(str(OUT / "gate_scripted.pt"))
print("\nScripted module output shapes:", tuple(reloaded(torch.rand(3, 4)).shape),
      tuple(reloaded(torch.rand(3, 4) * 10).shape))

# Things TorchScript cannot compile: arbitrary Python libraries, **kwargs,
# dynamic attribute creation... Mix: script the parts that need control flow
# and trace the rest; scripted functions can be called from traced code.

# --- 4. The modern alternative: torch.export --------------------------------
from torchvision import models

resnet = models.resnet18(weights=None).eval()
exported = torch.export.export(resnet, (torch.rand(1, 3, 224, 224),))
torch.export.save(exported, str(OUT / "resnet18_exported.pt2"))
loaded = torch.export.load(str(OUT / "resnet18_exported.pt2"))
x = torch.rand(1, 3, 224, 224)
print("\ntorch.export: same output as eager?",
      torch.allclose(loaded.module()(x), resnet(x), atol=1e-5))
print("Saved ->", OUT / "resnet18_exported.pt2")
