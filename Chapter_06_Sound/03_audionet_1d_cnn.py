"""
Chapter 6 — A Journey into Sound
Topic 3: AudioNet, a 1D CNN on the raw waveform

Book sections: "A CNN Model for ESC-50", "This Frequency Is My Universe"

Same ideas as an image CNN, but with 1D layers (Conv1d, BatchNorm1d,
MaxPool1d) because audio has one dimension (time) instead of two.

Run:
    python 03_audionet_1d_cnn.py --epochs 15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from audio_data import get_audio_loaders
from common import evaluate, get_device, set_seed, train


class AudioNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Conv1d(in_channels, out_channels, kernel_size, stride)
        self.conv1 = nn.Conv1d(1, 128, 80, 4)   # wide first kernel: 80 samples = 10 ms at 8 kHz
        self.bn1 = nn.BatchNorm1d(128)
        self.pool1 = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(128, 128, 3)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(4)
        self.conv3 = nn.Conv1d(128, 256, 3)
        self.bn3 = nn.BatchNorm1d(256)
        self.pool3 = nn.MaxPool1d(4)
        self.conv4 = nn.Conv1d(256, 512, 3)
        self.bn4 = nn.BatchNorm1d(512)
        self.pool4 = nn.MaxPool1d(4)
        # The book uses AvgPool1d(30), which only fits one input length.
        # Adaptive pooling averages over whatever time steps are left.
        self.avgPool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(512, num_classes)

    def forward(self, x):                           # x: [B, 1, samples]
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = self.avgPool(x)                         # [B, 512, 1]
        x = x.squeeze(-1)                           # [B, 512]
        return self.fc1(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data", default=None)
    parser.add_argument("--num-classes", type=int, default=10)
    args = parser.parse_args()

    set_seed(0)
    device = get_device()
    train_loader, val_loader, test_loader = get_audio_loaders(args.data, batch_size=32)

    audio_net = AudioNet(args.num_classes).to(device)
    x = next(iter(train_loader))[0][:2].to(device)
    print("Shape through AudioNet:")
    for name in ["conv1", "pool1", "conv2", "pool2", "conv3", "pool3", "conv4", "pool4", "avgPool"]:
        x = getattr(audio_net, name)(x)
        print(f"  {name:8s} -> {tuple(x.shape)}")

    optimizer = torch.optim.Adam(audio_net.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    train(audio_net, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)
    print(f"\nTest accuracy: {evaluate(audio_net, loss_fn, test_loader, device)[1]:.2%}")
