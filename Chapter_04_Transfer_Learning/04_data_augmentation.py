"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 4: Data augmentation with torchvision transforms

Book section: "Data Augmentation" / "Torchvision Transforms"

Augmentation shows the model slightly different versions of each image on
every epoch (flipped, cropped, recoloured...). The model then has to learn
what a "cat" is rather than memorising the training photos, which reduces
overfitting.

This script applies each transform the book covers to one image and saves
a labelled gallery so you can SEE what each one does.

Run:
    python 04_data_augmentation.py
    -> outputs/augmentation_gallery.png
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from common import draw_cat, outputs_dir

OUT = outputs_dir(__file__)
torch.manual_seed(0)
random.seed(0)

original = draw_cat(random.Random(7), 160)

# Each entry: (label, transform). The book's examples, one by one.
gallery = [
    ("Original", transforms.Lambda(lambda x: x)),
    ("ColorJitter(0.5,0.5,0.5,0.5)", transforms.ColorJitter(brightness=0.5, contrast=0.5,
                                                            saturation=0.5, hue=0.5)),
    ("RandomHorizontalFlip(p=1)", transforms.RandomHorizontalFlip(p=1.0)),
    ("RandomVerticalFlip(p=1)", transforms.RandomVerticalFlip(p=1.0)),
    ("RandomGrayscale(p=1)", transforms.RandomGrayscale(p=1.0)),
    ("RandomCrop(100)", transforms.RandomCrop(100)),
    ("RandomResizedCrop(160)", transforms.RandomResizedCrop(160, scale=(0.3, 1.0))),
    ("RandomRotation(45)", transforms.RandomRotation(45)),
    ("Pad(20, reflect)", transforms.Pad(20, padding_mode="reflect")),
    ("RandomAffine(10, shear=50)", transforms.RandomAffine(degrees=10, shear=50)),
    ("RandomAffine(translate)", transforms.RandomAffine(0, translate=(0.3, 0.3))),
    ("RandomPerspective(p=1)", transforms.RandomPerspective(distortion_scale=0.5, p=1.0)),
    ("GaussianBlur(9)", transforms.GaussianBlur(9, sigma=(2, 3))),
    ("RandomErasing (tensor)", transforms.Compose([transforms.ToTensor(),
                                                   transforms.RandomErasing(p=1.0),
                                                   transforms.ToPILImage()])),
    ("AutoAugment(ImageNet)", transforms.AutoAugment()),
    ("TrivialAugmentWide", transforms.TrivialAugmentWide()),
]

tile, cols = 180, 4
rows = (len(gallery) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tile, rows * (tile + 20)), "white")
draw = ImageDraw.Draw(sheet)
for i, (name, tf) in enumerate(gallery):
    img = tf(original).resize((tile - 10, tile - 10))
    x, y = (i % cols) * tile, (i // cols) * (tile + 20)
    sheet.paste(img, (x + 5, y + 5))
    draw.text((x + 5, y + tile - 3), name, fill="black")
    print(f"{i + 1:2d}. {name}")
sheet.save(OUT / "augmentation_gallery.png")
print("\nSaved ->", OUT / "augmentation_gallery.png")

# A typical training pipeline combines several with Compose. Use RANDOM
# transforms for training data only, never for validation or test data.
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
print("\nTypical training pipeline:\n", train_transforms)
print("Output tensor shape:", tuple(train_transforms(original).shape))
