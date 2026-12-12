"""
Chapter 7 — Debugging PyTorch Models
Topic 4: Finding slow code (flame graphs and profilers)

Book sections: "Flame Graphs", "Installing py-spy", "Reading Flame Graphs",
               "Fixing a Slow Transformation"

The book's story: training was slow because a custom transform (BadRandom)
added noise pixel by pixel in Python. A flame graph showed that this
transform took most of the time. The fix was to do the work as one
vectorised tensor operation, or on the GPU.

Run:
    python 04_profiling_flame_graphs.py

Real flame graph with py-spy (pip install py-spy):
    py-spy record -o outputs/flame.svg -- python 04_profiling_flame_graphs.py
    (open the .svg in a browser. Wide bars = where the time goes.)
"""

import cProfile
import pstats
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from torchvision import models, transforms

from common import draw_cat, get_device, outputs_dir

OUT = outputs_dir(__file__)
device = get_device()
img = draw_cat(random.Random(0), 64)
to_tensor = transforms.ToTensor()


# --- 1. The slow transform: a Python loop over every pixel -------------------
class BadRandom:
    def __call__(self, img):
        t = to_tensor(img)
        c, h, w = t.shape
        for ch in range(c):
            for y in range(h):
                for x in range(w):
                    t[ch, y, x] += random.gauss(0, 0.05)     # one Python call per pixel!
        return t

    def __repr__(self):
        return "BadRandom()"


# --- 2. The fix: one vectorised operation -------------------------------------
class GoodRandom:
    def __call__(self, img):
        t = to_tensor(img)
        return t + torch.randn_like(t) * 0.05

    def __repr__(self):
        return "GoodRandom()"


def time_it(fn, n=20):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000


bad_ms = time_it(lambda: BadRandom()(img), n=3)
good_ms = time_it(lambda: GoodRandom()(img))
print(f"BadRandom : {bad_ms:8.2f} ms per image")
print(f"GoodRandom: {good_ms:8.2f} ms per image  ({bad_ms / good_ms:.0f}x faster)")

# --- 3. Even better: add noise to the whole batch, on the GPU ----------------
def add_noise_gpu(tensor, device):
    random_noise = torch.randn_like(tensor, device=device) * 0.05
    return tensor.add_(random_noise)


batch = torch.rand(64, 3, 64, 64, device=device)
print(f"Batch noise on {device}: {time_it(lambda: add_noise_gpu(batch, device)):.3f} ms per 64 images")

# --- 4. cProfile: Python's built-in profiler (text "flame graph") ------------
print("\ncProfile of BadRandom, top 5 functions by total time:")
profiler = cProfile.Profile()
profiler.enable()
BadRandom()(img)
profiler.disable()
pstats.Stats(profiler).sort_stats("tottime").print_stats(5)

# --- 5. torch.profiler: what is slow inside the MODEL? -----------------------
model = models.resnet18(weights=None).to(device).eval()
x = torch.rand(8, 3, 224, 224, device=device)
activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
with torch.no_grad(), profile(activities=activities, record_shapes=True) as prof:
    with record_function("resnet18_inference"):
        model(x)
sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
print("torch.profiler, top operators:")
print(prof.key_averages().table(sort_by=sort_key, row_limit=8))
prof.export_chrome_trace(str(OUT / "resnet18_trace.json"))
print("Chrome trace saved ->", OUT / "resnet18_trace.json",
      "(open chrome://tracing or https://ui.perfetto.dev and load it)")
