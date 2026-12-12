"""
Chapter 1 — Getting Started with PyTorch
Topic 1: Is PyTorch installed, and can it see my GPU?

Book section: "Finally, PyTorch! (and Jupyter Notebook)"

Run:
    python 01_check_setup.py
"""

import platform

import torch

print("Python version :", platform.python_version())
print("PyTorch version:", torch.__version__)

# --- 1. GPU check -------------------------------------------------------------
# The very first thing the book runs is torch.cuda.is_available().
# True  -> PyTorch can use your NVIDIA GPU (fast training).
# False -> everything still works, just on the CPU (slower).
print("\nCUDA (NVIDIA GPU) available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("  GPU count :", torch.cuda.device_count())
    print("  GPU name  :", torch.cuda.get_device_name(0))
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU memory: {props.total_memory / 1024**3:.1f} GB")
    print("  CUDA ver. :", torch.version.cuda)
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("  Apple Silicon GPU (MPS) is available instead.")
else:
    print("  No GPU found - that's fine for learning, scripts will use the CPU.")

# --- 2. Our first tensor ------------------------------------------------------
# torch.rand(2, 2) -> a 2x2 grid of random numbers between 0 and 1
print("\nA random 2x2 tensor:")
print(torch.rand(2, 2))

# --- 3. The "device" pattern used in every later chapter ----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nScripts in this repo will run on:", device)
