# Chapter 4: Transfer Learning and Other Tricks

This chapter reuses a ResNet pretrained on ImageNet and adds the techniques that make training work well in practice: learning rate finding, differential learning rates, augmentation, progressive resizing and ensembles.

> The first run downloads ImageNet weights (ResNet-18 is about 45 MB, ResNet-50 about 100 MB) into `~/.cache/torch`. When you're offline, the scripts fall back to random weights and print a warning.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Transfer learning: freeze ResNet-50, replace `fc`, train the head | Transfer Learning with ResNet | `01_transfer_learning_resnet.py` |
| 2 | Learning rate range test (`find_lr`) and plot | Finding That Learning Rate | `02_find_learning_rate.py` |
| 3 | Unfreezing layers and optimizer parameter groups with different learning rates | Differential Learning Rates | `03_differential_learning_rates.py` |
| 4 | Gallery of torchvision transforms: ColorJitter, flips, crops, rotation, affine and more | Data Augmentation, Torchvision Transforms | `04_data_augmentation.py` |
| 5 | `Lambda` colour-space transform and a custom `Noise` transform class | Color Spaces and Lambda Transforms, Custom Transform Classes | `05_custom_transforms.py` |
| 6 | Progressive resizing: 64, then 128, then 224 | Start Small and Get Bigger! | `06_start_small_get_bigger.py` |
| 7 | Averaging the predictions of several models | Ensembles | `07_ensembles.py` |
| | Shared helpers: `build_transfer_model`, `imagenet_transforms` | | `transfer_utils.py` |

## Run

```bash
cd Chapter_04_Transfer_Learning
python 01_transfer_learning_resnet.py          # add --arch resnet18 for speed
python 02_find_learning_rate.py
python 03_differential_learning_rates.py
python 04_data_augmentation.py
python 05_custom_transforms.py
python 06_start_small_get_bigger.py
python 07_ensembles.py
```

## Corrections to the book's printed code
- `find_lr` in the book doesn't move batches to the device. The version here does, and it also smooths the loss the way fast.ai does.
- The book's ensemble snippet (`m[i].fit(input)`, `torch.stack(b)`) is pseudo-code. `07_ensembles.py` is a working version.
