"""
Chapter 8 — PyTorch in Production
Topic 4: TorchScript tracing

Book sections: "TorchScript", "Tracing"

torch.jit.trace runs the model once with an example input and RECORDS the
operations it performs. The result:
  * runs without the Python class definition (only the .pt file is needed)
  * can be loaded from C++ (libtorch, see the libtorch/ folder)
Pitfall: only the path the example input took is recorded. if/else and
loops that depend on the DATA are frozen.

Run:
    python 04_torchscript_tracing.py
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from catfish_model import DEFAULT_MODEL_PATH, CATfishModel, load_model

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

# --- 1. Trace the CATFISH model ------------------------------------------------
model = load_model() if DEFAULT_MODEL_PATH.exists() else CATfishModel().eval()
example = torch.rand(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example)

print("Traced model type:", type(traced_model).__name__)
print("TorchScript code of the top-level forward():")
print(traced_model.code)

# Same outputs as the original model:
x = torch.rand(2, 3, 224, 224)
print("Matches the eager model:", torch.allclose(model(x), traced_model(x), atol=1e-5))

# Save and load WITHOUT needing the CATfishModel class
traced_model.save(str(OUT / "catfish_traced.pt"))
loaded = torch.jit.load(str(OUT / "catfish_traced.pt"))
print("Saved & reloaded ->", OUT / "catfish_traced.pt", "| output", tuple(loaded(x).shape))


# --- 2. The pitfall: data-dependent control flow -----------------------------
def example_fn(x, y):
    if x.min() > y.min():          # depends on the VALUES in the tensors
        r = x
    else:
        r = y
    return r


with warnings.catch_warnings():
    warnings.simplefilter("ignore")    # tracing warns about exactly this problem
    traced_fn = torch.jit.trace(example_fn, (torch.rand(2), torch.rand(2) - 10))  # x branch taken

a, b = torch.zeros(2), torch.ones(2)                     # now y should be chosen
print("\nPython function returns :", example_fn(a, b))
print("Traced function returns :", traced_fn(a, b), " <- WRONG: the branch was frozen")
print("Traced graph:\n", traced_fn.code)
print("Fix: use torch.jit.script for code with if/loops (05_torchscript_scripting.py)")
