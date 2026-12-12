"""
The CATFISH model used by the production scripts (book: "Model Serving").

Keeping the model definition, its transforms and its loading code in ONE
small module means the training script, the web service, the Docker image
and the tests all agree on exactly the same thing.
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms

CLASSES = ["cat", "fish"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Book: "Setting Up the Model Parameters": read the location from an
# environment variable so the same container can load different models.
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "catfish_model.pth"
MODEL_LOCATION = os.environ.get("CATFISH_MODEL_LOCATION", str(DEFAULT_MODEL_PATH))

img_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class CATfishModel(nn.Module):
    """ResNet-18 with a 2-class head (the book uses ResNet-50; 18 keeps the image small)."""

    def __init__(self, pretrained_backbone=False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Sequential(
            nn.Linear(self.backbone.fc.in_features, 500), nn.ReLU(), nn.Dropout(),
            nn.Linear(500, len(CLASSES)))

    def forward(self, x):
        return self.backbone(x)


def load_model(location: str = MODEL_LOCATION) -> CATfishModel:
    """Load weights from a local path OR an http(s) URL (book: "Local Versus
    Cloud Storage"). For a URL, torch.hub downloads and caches the file."""
    model = CATfishModel()
    if location.startswith(("http://", "https://")):
        state = torch.hub.load_state_dict_from_url(location, map_location="cpu")
    else:
        state = torch.load(location, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()
