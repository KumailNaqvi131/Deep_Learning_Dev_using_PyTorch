"""
Chapter 1 — Getting Started with PyTorch
Topic 3: Tensor operations used throughout the book

Book section: "Tensor Operations"
  * max() / argmax()          -> which class did the network pick?
  * dtype conversion           -> LongTensor vs FloatTensor
  * in-place ops (trailing _)  -> save memory
  * view() vs reshape()        -> change shape (e.g. MNIST 784 -> 1x28x28)
  * permute()                  -> reorder dimensions (HWC -> CHW)

Run:
    python 03_tensor_operations.py
"""

import torch

torch.manual_seed(0)  # same random numbers every run


def show(title, value):
    print(f"\n# {title}\n{value}")


# --- 1. max and argmax ---------------------------------------------------------
# A network's final layer outputs one score per class. argmax() tells us
# WHICH class has the highest score -> that is the prediction.
scores = torch.tensor([0.1, 2.5, 0.3])          # scores for [cat, fish, dog]
show("scores", scores)
show("scores.max()", scores.max())
show("scores.argmax()  -> index of the predicted class", scores.argmax())
show("scores.max().item()  -> plain Python float", scores.max().item())

batch_scores = torch.rand(4, 3)                 # 4 images, 3 classes each
show("batch of scores (4 images x 3 classes)", batch_scores)
show("argmax(dim=1) -> predicted class per image", batch_scores.argmax(dim=1))

# --- 2. Changing the data type -------------------------------------------------
long_tensor = torch.tensor([[0, 0, 1], [1, 1, 1], [0, 0, 0]])
show("long_tensor.type()", long_tensor.type())
float_tensor = long_tensor.to(dtype=torch.float32)
show("after .to(dtype=torch.float32)", float_tensor.type())
# Shortcuts: .float(), .long(), .half()

# --- 3. In-place operations ----------------------------------------------------
# Most functions return a NEW tensor. Functions ending in "_" modify the
# tensor itself (no extra memory).
random_tensor = torch.rand(2, 2)
show("random_tensor", random_tensor)
show("random_tensor.log2()   (new tensor)", random_tensor.log2())
show("random_tensor unchanged", random_tensor)
random_tensor.log2_()
show("after random_tensor.log2_()  (changed in place!)", random_tensor)

# --- 4. Reshaping: view() vs reshape() -----------------------------------------
# MNIST digits are stored as 784 numbers but are really 1 x 28 x 28 images.
flat_tensor = torch.rand(784)
viewed_tensor = flat_tensor.view(1, 28, 28)
reshaped_tensor = flat_tensor.reshape(1, 28, 28)
show("flat_tensor.view(1, 28, 28).shape", viewed_tensor.shape)
show("flat_tensor.reshape(1, 28, 28).shape", reshaped_tensor.shape)
show("-1 means 'work it out for me':  reshape(-1, 28).shape", flat_tensor.reshape(-1, 28).shape)

# The total number of elements must stay the same:
try:
    flat_tensor.reshape(3, 28, 28)
except RuntimeError as err:
    show("reshape(3, 28, 28) fails because 3*28*28 != 784", err)

# view() SHARES memory with the original tensor:
flat_tensor[0] = 999.0
show("changed flat_tensor[0] -> viewed_tensor[0, 0, 0] changes too", viewed_tensor[0, 0, 0])

# view() needs contiguous memory; reshape() handles that for you.
t = torch.rand(3, 4).t()   # transposing makes it non-contiguous
show("t.is_contiguous()", t.is_contiguous())
try:
    t.view(12)
except RuntimeError as err:
    show("t.view(12) fails on non-contiguous tensors", str(err).split(".")[0])
show("t.reshape(12) works (book's advice: prefer reshape)", t.reshape(12).shape)
show("or t.contiguous().view(12)", t.contiguous().view(12).shape)

# --- 5. Rearranging dimensions with permute() ----------------------------------
# Image libraries store [height, width, channels];
# PyTorch wants      [channels, height, width].
hwc_tensor = torch.rand(640, 480, 3)
chw_tensor = hwc_tensor.permute(2, 0, 1)
show("HWC shape", hwc_tensor.shape)
show("after permute(2, 0, 1) -> CHW shape", chw_tensor.shape)

# --- 6. Adding / removing a dimension (used for single-image predictions) -------
img = torch.rand(3, 64, 64)
show("single image shape", img.shape)
show("img.unsqueeze(0) -> batch of 1", img.unsqueeze(0).shape)
show("img.unsqueeze(0).squeeze(0) -> back again", img.unsqueeze(0).squeeze(0).shape)
