"""
Chapter 1 — Getting Started with PyTorch
Topic 2: Tensors — the basic building block

Book section: "Tensors"

A tensor is a multi-dimensional array of numbers:
    rank 0 -> scalar      e.g. 7
    rank 1 -> vector      e.g. [1, 2, 3]
    rank 2 -> matrix      e.g. [[1, 2], [3, 4]]
    rank 3+ -> "cube" and beyond (an RGB image is rank 3: channels x height x width)

Run:
    python 02_tensors_basics.py
"""

import torch


def show(title, value):
    print(f"\n# {title}\n{value}")


# --- 1. Creating tensors --------------------------------------------------------
x = torch.tensor([[0, 0, 1], [1, 1, 1], [0, 0, 0]])
show("Tensor from a Python list", x)
show("Its shape (rows, cols)", x.shape)
show("Its rank (number of dimensions)", x.dim())

# --- 2. Indexing works just like Python lists / NumPy ---------------------------
x[0][0] = 5            # change the top-left element
show("After x[0][0] = 5", x)
show("Second row  x[1]", x[1])
show("Third column x[:, 2]", x[:, 2])

# --- 3. Special creation functions ---------------------------------------------
show("torch.zeros(2, 2)", torch.zeros(2, 2))
show("torch.ones(2, 3)", torch.ones(2, 3))
show("torch.rand(2, 2)   uniform [0, 1)", torch.rand(2, 2))
show("torch.randn(2, 2)  normal(mean=0, std=1)", torch.randn(2, 2))
show("torch.arange(0, 10, 2)", torch.arange(0, 10, 2))
show("torch.eye(3)  identity matrix", torch.eye(3))

# --- 4. Maths on tensors -------------------------------------------------------
# (The book prints `tensor.ones(...)`; the correct name is `torch.ones`.)
show("torch.ones(1, 2) + torch.ones(1, 2)", torch.ones(1, 2) + torch.ones(1, 2))
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
show("a * b   (element-wise)", a * b)
show("a @ b   (dot product)", a @ b)

# --- 5. Getting a plain Python number out -------------------------------------
value = torch.rand(1).item()
show("torch.rand(1).item()  -> a normal Python float", f"{value}  (type: {type(value).__name__})")

# --- 6. Moving tensors between CPU and GPU ------------------------------------
cpu_tensor = torch.rand(2)
show("cpu_tensor.device", cpu_tensor.device)
if torch.cuda.is_available():
    gpu_tensor = cpu_tensor.to("cuda")
    show("gpu_tensor.device  (after .to('cuda'))", gpu_tensor.device)
    # Tensors must be on the SAME device to be combined:
    show("gpu_tensor + gpu_tensor", gpu_tensor + gpu_tensor)
    back = gpu_tensor.to("cpu")
    show("Back on the CPU", back.device)
else:
    print("\n(No GPU: skipping the .to('cuda') demo.)")

# --- 7. Tensors <-> NumPy ------------------------------------------------------
np_array = x.numpy()
show("tensor.numpy()", np_array)
show("torch.from_numpy(array)", torch.from_numpy(np_array))
