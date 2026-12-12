"""
Chapter 2 — Image Classification with PyTorch
Topic 1: Datasets, transforms and DataLoaders

Book sections: "PyTorch and Data Loaders", "Building a Training Dataset",
               "Building Validation and Test Datasets"

  * Dataset    -> knows how many items there are and how to fetch item i
  * transforms -> resize / to-tensor / normalise each image
  * ImageFolder-> a ready-made Dataset for  root/<label>/<image>.png
  * DataLoader -> shuffles and groups items into batches (in parallel)

Run:
    python 01_datasets_and_dataloaders.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us `import common`

import torch
import torchvision
from torchvision import transforms

from common import make_image_dataset, outputs_dir, IMAGENET_MEAN, IMAGENET_STD

OUT = outputs_dir(__file__)


# --- 1. What a Dataset looks like on the inside --------------------------------
# Any class with __getitem__ and __len__ works as a PyTorch Dataset.
class SquaresDataset(torch.utils.data.Dataset):
    """Toy dataset: item i is (i, i*i)."""

    def __init__(self, n):
        self.n = n

    def __getitem__(self, index):
        x = torch.tensor([float(index)])
        y = torch.tensor([float(index ** 2)])
        return x, y

    def __len__(self):
        return self.n


toy = SquaresDataset(10)
print("len(toy) =", len(toy), "| toy[3] =", toy[3])

# --- 2. Our image data (cats vs fish) -------------------------------------------
data_root = make_image_dataset()  # draws the images the first time only
print("\nDataset folder:", data_root)

# --- 3. The transform pipeline -------------------------------------------------
img_transforms = transforms.Compose([
    transforms.Resize((64, 64)),            # same size for every image -> fast on GPU
    transforms.ToTensor(),                  # PIL image [H,W,C] 0-255 -> tensor [C,H,W] 0-1
    transforms.Normalize(mean=IMAGENET_MEAN,  # centre the values around 0
                         std=IMAGENET_STD),
])

# --- 4. Train / validation / test datasets ----------------------------------
# train -> used to update the model
# val   -> checked every epoch to spot overfitting (never used to update)
# test  -> final, one-off evaluation after training is finished
train_data = torchvision.datasets.ImageFolder(root=data_root / "train", transform=img_transforms)
val_data = torchvision.datasets.ImageFolder(root=data_root / "val", transform=img_transforms)
test_data = torchvision.datasets.ImageFolder(root=data_root / "test", transform=img_transforms)

print("Classes (from folder names):", train_data.classes)
print("Class -> index mapping     :", train_data.class_to_idx)
print(f"Sizes: train={len(train_data)}  val={len(val_data)}  test={len(test_data)}")

image, label = train_data[0]
print("\nOne item: image tensor", tuple(image.shape), "label", label,
      f"({train_data.classes[label]})")
print(f"Pixel values after Normalize: min={image.min():.2f} max={image.max():.2f}")

# --- 5. DataLoaders ------------------------------------------------------------
batch_size = 64
train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size)

images, labels = next(iter(train_loader))
print("\nOne batch of images:", tuple(images.shape), "-> [batch, channels, height, width]")
print("One batch of labels:", tuple(labels.shape), labels[:10].tolist(), "...")
print("Batches per epoch  :", len(train_loader))

# --- 6. Save a picture of the batch so you can see what the model sees ---------
# Undo the normalisation first, otherwise colours look strange.
mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
grid = torchvision.utils.make_grid(images[:16] * std + mean, nrow=8)
torchvision.utils.save_image(grid, OUT / "batch_preview.png")
print("\nSaved a preview of 16 training images to", OUT / "batch_preview.png")
