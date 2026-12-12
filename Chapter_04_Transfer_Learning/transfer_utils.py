"""
Helpers shared by the Chapter 4 scripts.

build_transfer_model() is exactly what 01_transfer_learning_resnet.py explains
step by step: take a pretrained ResNet, freeze it, and swap its final layer.
"""

import torch.nn as nn
from torchvision import models, transforms

from common import IMAGENET_MEAN, IMAGENET_STD

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}


def load_resnet(arch="resnet50", pretrained=True):
    """Load a ResNet. If the weight download fails (offline), fall back to
    random weights so the script still runs."""
    build, weights = ARCHS[arch]
    if pretrained:
        try:
            return build(weights=weights), True
        except Exception as err:  # no internet, proxy, etc.
            print(f"[warn] Could not download {arch} weights ({type(err).__name__}). "
                  "Using random weights instead, so expect lower accuracy.")
    return build(weights=None), False


def build_transfer_model(arch="resnet50", num_classes=2, pretrained=True):
    model, _ = load_resnet(arch, pretrained)

    # 1. Freeze every pretrained weight EXCEPT BatchNorm layers. BatchNorm stays
    #    trainable so its statistics can adapt to our images (book's advice).
    for name, param in model.named_parameters():
        if "bn" not in name:
            param.requires_grad = False

    # 2. Replace the 1000-class ImageNet head with our own small classifier.
    #    New layers have requires_grad=True by default.
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 500),
        nn.ReLU(),
        nn.Dropout(),
        nn.Linear(500, num_classes),
    )
    return model


def imagenet_transforms(size=224, augment=False):
    """Resize + normalise with ImageNet stats (what pretrained models expect)."""
    aug = [transforms.RandomHorizontalFlip(),
           transforms.ColorJitter(0.2, 0.2, 0.2)] if augment else []
    return transforms.Compose([
        transforms.Resize((size, size)),
        *aug,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
