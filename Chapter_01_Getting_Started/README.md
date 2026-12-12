# Chapter 1: Getting Started with PyTorch

This chapter covers setting up PyTorch and working with tensors, the data structure everything else is built on.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Check the install and the GPU | Finally, PyTorch! | `01_check_setup.py` |
| 2 | Tensors: creation, indexing, maths, CPU and GPU | Tensors | `02_tensors_basics.py` |
| 3 | `max`/`argmax`, dtypes, in-place ops, `view`/`reshape`, `permute` | Tensor Operations | `03_tensor_operations.py` |
| 4 | Broadcasting rules and the image-normalisation example | Tensor Broadcasting | `04_tensor_broadcasting.py` |
| 5 | Autograd and gradient descent by hand (bonus, preparation for Chapter 2) | Optimizing (Ch. 2) | `05_autograd_basics.py` |

## Run

```bash
cd Chapter_01_Getting_Started
python 01_check_setup.py
python 02_tensors_basics.py
python 03_tensor_operations.py
python 04_tensor_broadcasting.py
python 05_autograd_basics.py
```

## Key takeaways
- A tensor is an n-dimensional array that can live on the CPU or the GPU (`.to("cuda")`).
- `argmax()` turns a network's scores into a predicted class.
- Prefer `reshape()` over `view()`. Use `permute()` to convert images from HWC to CHW.
- Broadcasting compares shapes from the right. Two dimensions are compatible when they are equal or one of them is 1.
- The book's own setup sections (custom deep-learning machines, Colab, cloud providers) don't involve any code, so this folder doesn't cover them.
