"""
Chapter 3 — Convolutional Neural Networks
Topic 1: Convolutions, pooling and dropout (the new building blocks)

Book sections: "Convolutions", "Pooling", "Dropout"

Run:
    python 01_convolutions_pooling_dropout.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# =============================================================================
# 1. A convolution by hand (book Figure 3-1: 3x3 kernel over a 4x4 input)
# =============================================================================
image = torch.tensor([[1., 2., 3., 0.],
                      [0., 1., 2., 3.],
                      [3., 0., 1., 2.],
                      [2., 3., 0., 1.]])
kernel = torch.tensor([[1., 0., 1.],
                       [0., 1., 0.],
                       [1., 0., 1.]])

manual = torch.zeros(2, 2)
for i in range(2):              # slide the 3x3 window down...
    for j in range(2):          # ...and across
        patch = image[i:i + 3, j:j + 3]
        manual[i, j] = (patch * kernel).sum()   # multiply element-wise, then add up
print("Manual convolution result:\n", manual)

# Same thing with PyTorch (conv2d wants [batch, channels, H, W])
torch_result = F.conv2d(image.view(1, 1, 4, 4), kernel.view(1, 1, 3, 3))
print("F.conv2d result:\n", torch_result[0, 0])

# A kernel that detects vertical edges:
edge = torch.zeros(1, 1, 6, 6)
edge[..., 3:] = 1.0                                  # left half 0, right half 1
sobel_x = torch.tensor([[[[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]]])
print("\nVertical-edge detector output (big numbers = edge found):\n",
      F.conv2d(edge, sobel_x)[0, 0])

# =============================================================================
# 2. nn.Conv2d: channels, kernel size, stride, padding
# =============================================================================
x = torch.rand(1, 3, 64, 64)                         # one RGB 64x64 image


def out_size(n, k, s=1, p=0):
    """Output size formula: floor((n + 2p - k) / s) + 1"""
    return (n + 2 * p - k) // s + 1


for k, s, p in [(3, 1, 0), (3, 1, 1), (5, 2, 2), (11, 4, 2)]:
    conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=k, stride=s, padding=p)
    y = conv(x)
    print(f"Conv2d(k={k:2d}, stride={s}, pad={p}): {tuple(x.shape)} -> {tuple(y.shape)}"
          f"   formula says {out_size(64, k, s, p)}")

conv = nn.Conv2d(3, 16, kernel_size=3)
print("\nConv2d(3, 16, 3) learns", conv.weight.shape, "weights + 16 biases =",
      conv.weight.numel() + conv.bias.numel(), "parameters")
print("(A Linear layer on a flat 64x64x3 image -> 16 outputs would need",
      64 * 64 * 3 * 16 + 16, "parameters!)")

# =============================================================================
# 3. Pooling: shrink the image while keeping the important values
# =============================================================================
t = torch.tensor([[[[1., 2., 1., 0.],
                    [4., 3., 0., 1.],
                    [0., 1., 5., 2.],
                    [1., 0., 2., 6.]]]])
print("\nInput 4x4:\n", t[0, 0])
print("MaxPool2d(2)  -> biggest value in each 2x2 block:\n", nn.MaxPool2d(2)(t)[0, 0])
print("AvgPool2d(2)  -> average of each 2x2 block:\n", nn.AvgPool2d(2)(t)[0, 0])

# AdaptiveAvgPool2d: you choose the OUTPUT size, PyTorch works out the rest.
# This is why CNNNet / ResNet accept images of (almost) any size.
adaptive = nn.AdaptiveAvgPool2d((6, 6))
for size in (64, 128, 224):
    feat = torch.rand(1, 256, size // 8, size // 8)
    print(f"AdaptiveAvgPool2d((6,6)): {tuple(feat.shape)} -> {tuple(adaptive(feat).shape)}")

# =============================================================================
# 4. Dropout: randomly zero some activations during TRAINING only
# =============================================================================
dropout = nn.Dropout(p=0.5)
activations = torch.ones(10)
dropout.train()
print("\nDropout in train mode:", dropout(activations).tolist())
print("  (kept values are scaled by 1/(1-p) = 2 so the expected sum is unchanged)")
dropout.eval()
print("Dropout in eval mode :", dropout(activations).tolist(), " <- does nothing")
print("This is why we always call model.train() / model.eval()!")
