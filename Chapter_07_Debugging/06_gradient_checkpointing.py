"""
Chapter 7 — Debugging PyTorch Models
Topic 6: Gradient checkpointing (trade compute for memory)

Book section: "Gradient Checkpointing"

Normally every layer's output is kept in memory until backward(). With
checkpointing, the model is split into chunks and only each chunk's INPUT is
saved. During backward the chunk is re-run to rebuild the rest. Memory goes
down and time goes up (roughly one extra forward pass).

Run:
    python 06_gradient_checkpointing.py
"""

import time

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint_sequential


class CheckpointedAlexNet(nn.Module):
    """AlexNet (as in Chapter 3) with checkpointed feature/classifier blocks.

    Gotcha: torchvision's AlexNet uses nn.ReLU(inplace=True). In-place ops
    overwrite tensors that checkpointing needs when it re-runs a chunk,
    giving "modified by an inplace operation" errors. Use plain nn.ReLU().
    """

    def __init__(self, num_classes=1000, chunks=2):
        super().__init__()
        self.chunks = chunks
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
            nn.Dropout(), nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x, use_checkpoint=True):
        if use_checkpoint:
            x = checkpoint_sequential(self.features, self.chunks, x, use_reentrant=False)
        else:
            x = self.features(x)
        x = torch.flatten(self.avgpool(x), 1)
        if use_checkpoint:
            return checkpoint_sequential(self.classifier, self.chunks, x, use_reentrant=False)
        return self.classifier(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckpointedAlexNet(chunks=4).to(device)
x = torch.rand(128, 3, 224, 224, device=device)

# Same result either way:
torch.manual_seed(0); model.eval()
with torch.no_grad():
    same = torch.allclose(model(x[:2], True), model(x[:2], False), atol=1e-5)
print("Checkpointed and normal forward give the same output:", same)
model.train()

for use_ckpt in (False, True):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        model.zero_grad()
        model(x, use_checkpoint=use_ckpt).sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak = f"{torch.cuda.max_memory_allocated() / 1024 ** 2:7.0f} MB peak"
    else:
        peak = "(memory stats need a CUDA GPU)"
    print(f"checkpointing={str(use_ckpt):5s}: {peak}, {(time.perf_counter() - t0) / 3 * 1000:6.0f} ms/step")

print("\nUse it when a model or batch doesn't fit in GPU memory. Expect ~20-30% slower steps.")
