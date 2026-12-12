"""
Chapter 7 — Debugging PyTorch Models
Topic 5: Debugging GPU issues (memory, OOM errors, mixed precision)

Book sections: "Debugging GPU Issues", "Checking Your GPU"

Run:
    python 05_gpu_debugging.py
"""

import shutil
import subprocess

import torch
from torchvision import models

if not torch.cuda.is_available():
    print("No CUDA GPU found; this script only demonstrates GPU tools.")
    raise SystemExit(0)

device = torch.device("cuda")

# --- 1. nvidia-smi: the first thing to check -----------------------------------
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                          "--format=csv"], capture_output=True, text=True).stdout)
    print("Tip: `watch -n 1 nvidia-smi` in another terminal while training.\n")


def mb(x):
    return f"{x / 1024 ** 2:8.1f} MB"


# --- 2. How much memory is PyTorch using? -----------------------------------
print("Allocated (live tensors):", mb(torch.cuda.memory_allocated()))
model = models.resnet50(weights=None).to(device)
print("After loading ResNet-50 :", mb(torch.cuda.memory_allocated()))

torch.cuda.reset_peak_memory_stats()
x = torch.rand(32, 3, 224, 224, device=device)
loss = model(x).sum()
print("After forward (batch 32):", mb(torch.cuda.memory_allocated()), " <- activations kept for backward")
loss.backward()
print("Peak during fwd+bwd     :", mb(torch.cuda.max_memory_allocated()))
print("Reserved by the caching allocator:", mb(torch.cuda.memory_reserved()))

# --- 3. Freeing memory ------------------------------------------------------
del x, loss
model.zero_grad(set_to_none=True)
torch.cuda.empty_cache()           # return cached blocks to the driver (nvidia-smi drops)
print("After del + empty_cache :", mb(torch.cuda.memory_allocated()))

# --- 4. Catching an out-of-memory error --------------------------------------
try:
    huge = torch.empty(1024, 1024, 1024, 64, device=device)   # 256 GB, cannot fit
except torch.cuda.OutOfMemoryError as err:
    print("\nCaught OOM:", str(err).split(".")[0])
    print("Fixes: smaller batch, smaller images, mixed precision, gradient checkpointing (06_*.py)")

# --- 5. Find the largest batch that fits --------------------------------------
def fits(batch_size):
    try:
        out = model(torch.rand(batch_size, 3, 224, 224, device=device))
        out.sum().backward()
        return True
    except torch.cuda.OutOfMemoryError:
        return False
    finally:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()


bs = 16
while bs <= 512 and fits(bs):
    bs *= 2
print(f"\nResNet-50 training at 224px: largest power-of-two batch that fits ~ {bs // 2}")

# --- 6. Mixed precision (float16/bfloat16): about half the memory, often faster
torch.cuda.reset_peak_memory_stats()
with torch.autocast(device_type="cuda", dtype=torch.float16):
    out = model(torch.rand(32, 3, 224, 224, device=device))
    print("\nautocast output dtype:", out.dtype)
out.float().sum().backward()
print("Peak with autocast (batch 32):", mb(torch.cuda.max_memory_allocated()))
print("In training, use torch.amp.GradScaler('cuda') with float16 to avoid underflow.")

print("\nFull memory report: print(torch.cuda.memory_summary())")
