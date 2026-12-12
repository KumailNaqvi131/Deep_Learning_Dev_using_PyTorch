"""
Chapter 3 — Convolutional Neural Networks
Topic 2: Our first convolutional model (CNNNet, an AlexNet-style network)

Book section: "Our First Convolutional Model"

CNNNet has two parts:
    features   -> Conv2d / ReLU / MaxPool2d blocks that find visual patterns
    classifier -> Dropout + Linear layers that turn patterns into class scores

Run:
    python 02_cnnnet_training.py
    python 02_cnnnet_training.py --epochs 15 --image-size 128
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from common import (count_parameters, evaluate, get_device, get_image_loaders,
                    outputs_dir, set_seed, train)

OUT = outputs_dir(__file__)


class CNNNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))   # always 6x6, whatever the input size
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)        # [B, 256, 6, 6] -> [B, 9216]
        return self.classifier(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    set_seed(0)
    device = get_device()
    model = CNNNet().to(device)
    print(model)
    print(f"\nTrainable parameters: {count_parameters(model):,}")

    # Watch the shape change through the feature extractor
    x = torch.rand(1, 3, args.image_size, args.image_size, device=device)
    print("\nShape through `features`:")
    for layer in model.features:
        x = layer(x)
        if isinstance(layer, (nn.Conv2d, nn.MaxPool2d)):
            print(f"  {layer.__class__.__name__:10s} -> {tuple(x.shape)}")

    train_loader, val_loader, test_loader = get_image_loaders(args.data, image_size=args.image_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(f"\nTraining CNNNet on {device} ...")
    train(model, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)

    _, test_acc = evaluate(model, loss_fn, test_loader, device)
    print(f"\nTest accuracy: {test_acc:.2%}  (compare with SimpleNet in Chapter 2)")
    torch.save(model.state_dict(), OUT / "cnnnet.pth")
    print("Saved ->", OUT / "cnnnet.pth")
