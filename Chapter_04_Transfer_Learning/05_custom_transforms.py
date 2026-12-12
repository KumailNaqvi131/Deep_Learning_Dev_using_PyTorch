"""
Chapter 4 — Transfer Learning and Other Tricks
Topic 5: Color spaces, Lambda transforms and custom transform classes

Book sections: "Color Spaces and Lambda Transforms", "Custom Transform Classes"

  * transforms.Lambda(fn)  -> wrap any function as a transform
  * A custom class just needs __call__ (and a nice __repr__)

Run:
    python 05_custom_transforms.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
from torchvision import transforms

from common import draw_fish, outputs_dir

OUT = outputs_dir(__file__)
random.seed(0)
torch.manual_seed(0)


# --- 1. A Lambda transform: switch to a random colour space -------------------
def _random_colour_space(x: Image.Image) -> Image.Image:
    """Convert to HSV, then back to RGB *without* converting the values,
    so the hue/saturation/value numbers are read as red/green/blue.
    The image looks very different but its shapes are unchanged."""
    output = x.convert("HSV")
    return Image.frombytes("RGB", output.size, output.tobytes())


colour_transform = transforms.Lambda(_random_colour_space)
# Apply it only 50% of the time:
random_colour_transform = transforms.RandomApply([colour_transform], p=0.5)


# --- 2. A custom transform class: add Gaussian noise ------------------------
class Noise:
    """Adds Gaussian noise to a tensor (use AFTER ToTensor)."""

    def __init__(self, mean=0.0, stddev=0.1):
        self.mean = mean
        self.stddev = stddev

    def __call__(self, tensor):
        noise = torch.zeros_like(tensor).normal_(self.mean, self.stddev)
        return tensor.add_(noise)

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, stddev={self.stddev})"


# --- 3. Use them inside a normal Compose pipeline ----------------------------
custom_transform_pipeline = transforms.Compose([
    transforms.Resize((128, 128)),
    random_colour_transform,             # PIL image in, PIL image out
    transforms.ToTensor(),
    Noise(0.0, 0.1),                     # tensor in, tensor out
    transforms.Lambda(lambda t: t.clamp(0, 1)),
])
print(custom_transform_pipeline)

# --- 4. Visualise ------------------------------------------------------------
fish = draw_fish(random.Random(11), 128)
to_pil = transforms.ToPILImage()
panels = [
    ("original", fish),
    ("HSV-as-RGB", colour_transform(fish)),
    ("noise 0.1", to_pil(Noise(0, 0.1)(transforms.ToTensor()(fish)).clamp(0, 1))),
    ("full pipeline", to_pil(custom_transform_pipeline(fish))),
    ("full pipeline", to_pil(custom_transform_pipeline(fish))),
]
sheet = Image.new("RGB", (128 * len(panels), 128))
for i, (_, img) in enumerate(panels):
    sheet.paste(img.resize((128, 128)), (128 * i, 0))
sheet.save(OUT / "custom_transforms.png")
print("\nPanels:", " | ".join(n for n, _ in panels))
print("Saved ->", OUT / "custom_transforms.png")
