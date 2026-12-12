"""
The "cats vs. fish" image dataset used in Chapters 2, 3, 4, 7, 8 and 9.

The book downloads cat and fish photos from ImageNet (those URLs are mostly
dead now). To keep every script runnable offline, we *draw* simple cartoon
cats and fish with Pillow and save them in the exact folder layout the book
uses with `torchvision.datasets.ImageFolder`:

    data/cats_fish/
        train/cat/*.png   train/fish/*.png
        val/cat/*.png     val/fish/*.png
        test/cat/*.png    test/fish/*.png

Want real photos instead? Put your own images in the same layout and pass
`--data /path/to/your/folder` to any script that trains on images.
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter
import torch
import torchvision
from torchvision import transforms

from common.utils import DATA_ROOT

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSES = ["cat", "fish"]  # ImageFolder sorts folder names alphabetically


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _rand_color(rng, low=0, high=255):
    return tuple(rng.randint(low, high) for _ in range(3))


def _background(rng, size):
    """Random background: plain colour or a vertical gradient + a few blobs."""
    img = Image.new("RGB", (size, size), _rand_color(rng, 120, 255))
    draw = ImageDraw.Draw(img)
    if rng.random() < 0.5:  # gradient
        top, bottom = _rand_color(rng, 100, 255), _rand_color(rng, 100, 255)
        for y in range(size):
            t = y / size
            c = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
            draw.line([(0, y), (size, y)], fill=c)
    for _ in range(rng.randint(0, 4)):  # distractor blobs
        x, y, r = rng.randint(0, size), rng.randint(0, size), rng.randint(3, size // 8)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=_rand_color(rng, 80, 255))
    return img, draw


def draw_cat(rng: random.Random, size: int = 128) -> Image.Image:
    """Round face + two triangular ears + eyes + whiskers."""
    img, d = _background(rng, size)
    cx, cy = rng.randint(size // 3, 2 * size // 3), rng.randint(size // 3 + 8, 2 * size // 3)
    r = rng.randint(size // 6, size // 4)
    fur = _rand_color(rng, 0, 200)
    # ears
    d.polygon([(cx - r, cy - r // 3), (cx - r // 2, cy - r - r // 2), (cx - r // 5, cy - r)], fill=fur)
    d.polygon([(cx + r, cy - r // 3), (cx + r // 2, cy - r - r // 2), (cx + r // 5, cy - r)], fill=fur)
    # face
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fur)
    # eyes + nose
    e = max(2, r // 5)
    eye = (rng.randint(150, 255), rng.randint(150, 255), 0)
    d.ellipse([cx - r // 2 - e, cy - r // 4 - e, cx - r // 2 + e, cy - r // 4 + e], fill=eye)
    d.ellipse([cx + r // 2 - e, cy - r // 4 - e, cx + r // 2 + e, cy - r // 4 + e], fill=eye)
    d.polygon([(cx - e, cy + e), (cx + e, cy + e), (cx, cy + 2 * e)], fill=(255, 120, 150))
    # whiskers
    for dy in (-2, 2):
        d.line([(cx - r // 4, cy + 2 * e + dy), (cx - r - 6, cy + 2 * e + dy * 3)], fill=(0, 0, 0))
        d.line([(cx + r // 4, cy + 2 * e + dy), (cx + r + 6, cy + 2 * e + dy * 3)], fill=(0, 0, 0))
    return img.filter(ImageFilter.GaussianBlur(rng.random() * 0.8))


def draw_fish(rng: random.Random, size: int = 128) -> Image.Image:
    """Oval body + triangular tail + one eye, facing left or right."""
    img, d = _background(rng, size)
    cx, cy = rng.randint(size // 3, 2 * size // 3), rng.randint(size // 3, 2 * size // 3)
    w, h = rng.randint(size // 5, size // 3), rng.randint(size // 10, size // 6)
    body = _rand_color(rng, 0, 255)
    facing = rng.choice([-1, 1])  # -1 = facing left
    tail_x = cx - facing * w
    d.polygon([(tail_x, cy), (tail_x - facing * w // 2, cy - h), (tail_x - facing * w // 2, cy + h)], fill=body)
    d.ellipse([cx - w, cy - h, cx + w, cy + h], fill=body)
    # fin
    d.polygon([(cx, cy - h), (cx - facing * w // 3, cy - h - h // 2), (cx - facing * w // 2, cy - h // 2)], fill=body)
    # eye
    ex, e = cx + facing * (w // 2), max(2, h // 4)
    d.ellipse([ex - e, cy - h // 3 - e, ex + e, cy - h // 3 + e], fill=(255, 255, 255))
    d.ellipse([ex - e // 2, cy - h // 3 - e // 2, ex + e // 2, cy - h // 3 + e // 2], fill=(0, 0, 0))
    return img.filter(ImageFilter.GaussianBlur(rng.random() * 0.8))


# ---------------------------------------------------------------------------
# Dataset creation
# ---------------------------------------------------------------------------
def make_image_dataset(root: Path = DATA_ROOT / "cats_fish",
                       n_train: int = 400, n_val: int = 100, n_test: int = 100,
                       size: int = 128, seed: int = 0) -> Path:
    """Create the cats/fish ImageFolder dataset (only the first time)."""
    root = Path(root)
    marker = root / ".complete"
    if marker.exists():
        return root
    print(f"[data] Drawing synthetic cats & fish into {root} (one-time, a few seconds)...")
    rng = random.Random(seed)
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        for label, fn in (("cat", draw_cat), ("fish", draw_fish)):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n // 2):
                fn(rng, size).save(folder / f"{label}_{i:04d}.png")
    marker.touch()
    return root


def default_transforms(image_size: int = 64):
    """The Chapter 2 transform pipeline: resize -> tensor -> normalise."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_image_loaders(data_dir=None, image_size: int = 64, batch_size: int = 64,
                      train_transforms=None, eval_transforms=None, num_workers: int = 2):
    """Return (train_loader, val_loader, test_loader) for the cats/fish data."""
    data_dir = Path(data_dir) if data_dir else make_image_dataset()
    train_tf = train_transforms or default_transforms(image_size)
    eval_tf = eval_transforms or default_transforms(image_size)

    train_data = torchvision.datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_data = torchvision.datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_data = torchvision.datasets.ImageFolder(data_dir / "test", transform=eval_tf)

    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=torch.cuda.is_available())
    return (torch.utils.data.DataLoader(train_data, shuffle=True, **kw),
            torch.utils.data.DataLoader(val_data, shuffle=False, **kw),
            torch.utils.data.DataLoader(test_data, shuffle=False, **kw))
