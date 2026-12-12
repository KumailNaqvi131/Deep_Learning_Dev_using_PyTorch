"""
Chapter 1 — Getting Started with PyTorch
Topic 4: Broadcasting — operations between tensors of different shapes

Book section: "Tensor Broadcasting"

Rule (compare shapes from the LAST dimension backwards). Two dimensions are
compatible when:
    1. they are equal, or
    2. one of them is 1  (it gets "stretched" to match)

Run:
    python 04_tensor_broadcasting.py
"""

import torch


def show(title, value):
    print(f"\n# {title}\n{value}")


# --- 1. Scalar + tensor ---------------------------------------------------------
m = torch.ones(3, 3)
show("ones(3,3) + 1   (the 1 is stretched everywhere)", m + 1)

# --- 2. [3, 3] + [1, 3]  -> works ---------------------------------------------
row = torch.tensor([[10.0, 20.0, 30.0]])          # shape [1, 3]
show("ones(3,3) + [[10, 20, 30]]  (row copied to every row)", m + row)

# --- 3. [3, 3] + [3, 1]  -> works ---------------------------------------------
col = torch.tensor([[1.0], [2.0], [3.0]])         # shape [3, 1]
show("ones(3,3) + [[1],[2],[3]]  (column copied to every column)", m + col)

# --- 4. [3, 1] + [1, 3] -> both stretch -> [3, 3] -----------------------------
show("col + row  -> an addition table", col + row)

# --- 5. [2, 2] + [3, 3] -> FAILS ---------------------------------------------
try:
    torch.ones(2, 2) + torch.ones(3, 3)
except RuntimeError as err:
    show("ones(2,2) + ones(3,3) fails", err)

# --- 6. A real deep-learning example: normalising a batch of images -----------
# A batch of 8 RGB images: shape [8, 3, 64, 64]
images = torch.rand(8, 3, 64, 64)
# Per-channel mean/std have shape [3]; reshape to [3, 1, 1] so they line up
# with the channel dimension and broadcast across height and width.
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
normalised = (images - mean) / std
show("batch shape", images.shape)
show("mean shape used for broadcasting", mean.shape)
show("normalised batch shape (unchanged)", normalised.shape)

# Broadcasting is also faster than building the big tensor yourself:
manual = mean.expand(8, 3, 64, 64)   # what broadcasting does behind the scenes
show("same result as manual expand?", torch.allclose(images - mean, images - manual))
