"""
Chapter 6 — A Journey into Sound
Topic 5: Classifying spectrograms with a pretrained ResNet (transfer learning)

Book sections: "A New Dataset" (precomputed spectrograms), "A Wild ResNet
Appears", "Finding a Learning Rate"

Once sound is an image (a spectrogram), all of Chapter 4 applies: take a
pretrained ResNet, swap the final layer, and fine-tune. ImageNet models
expect 3 colour channels, so we repeat the 1-channel spectrogram 3 times.

Run:
    python 05_spectrogram_resnet.py --epochs 5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torchvision import models

from audio_data import get_audio_loaders
from common import evaluate, get_device, set_seed, train


class SpecResNet(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            self.resnet = models.resnet18(weights=weights)
        except Exception as err:
            print(f"[warn] weight download failed ({type(err).__name__}); using random weights")
            self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, spec):                 # spec: [B, 1, n_mels, frames]
        x = spec.repeat(1, 3, 1, 1)          # fake RGB: [B, 3, n_mels, frames]
        return self.resnet(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--data", default=None)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(0)
    device = get_device()
    train_loader, val_loader, test_loader = get_audio_loaders(args.data, mel=True, batch_size=32)
    spec, _ = next(iter(train_loader))
    print("Spectrogram batch:", tuple(spec.shape), "[batch, 1, mel bands, time frames]")

    model = SpecResNet(args.num_classes, pretrained=not args.no_pretrained).to(device)
    # Fine-tune everything, but the new head learns 10x faster (differential LRs, Ch. 4)
    head = list(model.resnet.fc.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("resnet.fc")]
    optimizer = torch.optim.Adam([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}])
    loss_fn = nn.CrossEntropyLoss()
    train(model, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)
    print(f"\nTest accuracy: {evaluate(model, loss_fn, test_loader, device)[1]:.2%}")
    print("Tip: run Chapter 4's find_lr on this model to tune the learning rates.")
