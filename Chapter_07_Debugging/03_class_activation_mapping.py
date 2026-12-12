"""
Chapter 7 — Debugging PyTorch Models
Topic 3: Class Activation Mapping (CAM): where is the model looking?

Book section: "Class Activation Mapping"

For a ResNet: final conv features [512, 7, 7] -> global average pool -> fc.
Weight the 512 feature maps by the fc weights of the predicted class and add
them up. The result is a 7x7 heatmap of the regions that pushed the model
toward that class. Upscale it and lay it over the image.

Run:
    python 03_class_activation_mapping.py
    -> outputs/cam_*.png
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from common import (CLASSES, IMAGENET_MEAN, IMAGENET_STD, draw_cat, draw_fish,
                    get_device, get_image_loaders, outputs_dir, set_seed, train)

OUT = outputs_dir(__file__)
set_seed(0)
device = get_device()

# --- 1. A quick cats-vs-fish ResNet-18 (plain Linear head, as CAM needs) -----
try:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
except Exception:
    print("[warn] no pretrained weights available; CAM will be less meaningful")
    model = models.resnet18(weights=None)
model.fc = nn.Linear(512, 2)
model.to(device)

tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
train_loader, val_loader, _ = get_image_loaders(batch_size=32, train_transforms=tf, eval_transforms=tf)
train(model, torch.optim.Adam(model.parameters(), lr=1e-4), nn.CrossEntropyLoss(),
      train_loader, val_loader, epochs=2, device=device)
model.eval()


# --- 2. A hook that saves the final conv layer's output (book's SaveActivations)
class SaveActivations:
    activations = None

    def __init__(self, m):
        self.hook = m.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, inputs, output):
        self.features = output.detach()

    def remove(self):
        self.hook.remove()


final_layer = model.layer4
activated_features = SaveActivations(final_layer)


# --- 3. Compute the CAM --------------------------------------------------------
def get_cam(feature_conv, weight_fc, class_idx):
    """feature_conv: [1, C, h, w]; weight_fc: [num_classes, C]."""
    _, c, h, w = feature_conv.shape
    cam = weight_fc[class_idx] @ feature_conv.reshape(c, h * w)      # [h*w]
    cam = cam.reshape(h, w)
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)                                  # 0..1


def overlay(img: Image.Image, cam: torch.Tensor) -> Image.Image:
    heat = F.interpolate(cam[None, None], size=img.size[::-1], mode="bilinear")[0, 0]
    heat_rgb = torch.stack([heat, heat * 0.3, 1 - heat], dim=-1)     # red = important
    heat_img = Image.fromarray((heat_rgb.cpu().numpy() * 255).astype("uint8"))
    return Image.blend(img.convert("RGB"), heat_img, alpha=0.45)


rng = random.Random(123)
weight_fc = model.fc.weight.detach()
for name, img in [("cat", draw_cat(rng, 224)), ("fish", draw_fish(rng, 224))]:
    with torch.no_grad():
        probs = model(tf(img).unsqueeze(0).to(device)).softmax(1)[0]
    pred = probs.argmax().item()
    cam = get_cam(activated_features.features, weight_fc, pred)
    side_by_side = Image.new("RGB", (448, 224))
    side_by_side.paste(img, (0, 0))
    side_by_side.paste(overlay(img, cam), (224, 0))
    side_by_side.save(OUT / f"cam_{name}.png")
    print(f"{name} image -> predicted {CLASSES[pred]} ({probs[pred]:.0%}); CAM saved to outputs/cam_{name}.png")

activated_features.remove()
