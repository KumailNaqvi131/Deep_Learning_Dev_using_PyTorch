"""
Chapter 6 — A Journey into Sound
Topic 7: SpecAugment (frequency and time masking)

Book sections: "SpecAugment", "Frequency masking", "Time masking"

Google's SpecAugment hides random horizontal bands (frequencies) and
vertical bands (time steps) of the spectrogram, so the model can't rely on
any single frequency or moment.

Run:
    python 07_specaugment.py              # visualise + train with masking
    python 07_specaugment.py --epochs 0   # visualise only
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib.util

import torch
import torch.nn as nn
import torchaudio
from PIL import Image
from torchvision import transforms

from audio_data import ESC50Mel, get_audio_loaders, make_audio_dataset
from common import evaluate, get_device, outputs_dir, set_seed, train

OUT = outputs_dir(__file__)


class FrequencyMask:
    """Book version: mask up to `max_width` consecutive mel bands."""

    def __init__(self, max_width, use_mean=True):
        self.max_width = max_width
        self.use_mean = use_mean

    def __call__(self, tensor):              # tensor: [channels, freq, time]
        start = random.randrange(0, tensor.shape[1])
        end = start + random.randrange(1, self.max_width + 1)
        tensor = tensor.clone()
        tensor[:, start:end, :] = tensor.mean() if self.use_mean else 0
        return tensor

    def __repr__(self):
        return f"{self.__class__.__name__}(max_width={self.max_width}, use_mean={self.use_mean})"


class TimeMask:
    """Book version: mask up to `max_width` consecutive time frames."""

    def __init__(self, max_width, use_mean=True):
        self.max_width = max_width
        self.use_mean = use_mean

    def __call__(self, tensor):
        start = random.randrange(0, tensor.shape[2])
        end = start + random.randrange(1, self.max_width + 1)
        tensor = tensor.clone()
        tensor[:, :, start:end] = tensor.mean() if self.use_mean else 0
        return tensor

    def __repr__(self):
        return f"{self.__class__.__name__}(max_width={self.max_width}, use_mean={self.use_mean})"


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=5)
args = parser.parse_args()
set_seed(0)
random.seed(0)

# --- 1. Visualise ------------------------------------------------------------
spec, _ = ESC50Mel(make_audio_dataset())[0]
variants = {
    "original": spec,
    "FrequencyMask(10)": FrequencyMask(10)(spec),
    "TimeMask(30)": TimeMask(30)(spec),
    "both": TimeMask(30)(FrequencyMask(10)(spec)),
    # torchaudio has built-in versions too:
    "torchaudio Freq+Time": torchaudio.transforms.TimeMasking(30)(
        torchaudio.transforms.FrequencyMasking(10)(spec)),
}


def to_img(s):
    s = s[0].flip(0)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    return Image.fromarray((s.numpy() * 255).astype("uint8")).resize((s.shape[1], 96))


tiles = [to_img(v) for v in variants.values()]
sheet = Image.new("L", (tiles[0].width, 100 * len(tiles)), 255)
for i, t in enumerate(tiles):
    sheet.paste(t, (0, i * 100))
sheet.save(OUT / "specaugment.png")
print("Rows:", " | ".join(variants))
print("Saved ->", OUT / "specaugment.png")

# --- 2. Train SpecResNet with SpecAugment on the training set ----------------
if args.epochs > 0:
    spec_resnet = importlib.util.spec_from_file_location(
        "spec_resnet", Path(__file__).with_name("05_spectrogram_resnet.py"))
    module = importlib.util.module_from_spec(spec_resnet)
    spec_resnet.loader.exec_module(module)

    spec_augment = transforms.Compose([
        transforms.RandomApply([FrequencyMask(8)], p=0.5),
        transforms.RandomApply([TimeMask(25)], p=0.5),
    ])
    device = get_device()
    train_loader, val_loader, test_loader = get_audio_loaders(
        mel=True, batch_size=32, spec_transform=spec_augment)   # masks applied to TRAIN only
    model = module.SpecResNet(10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()
    print("\nTraining SpecResNet with SpecAugment:")
    train(model, optimizer, loss_fn, train_loader, val_loader, args.epochs, device)
    print(f"Test accuracy: {evaluate(model, loss_fn, test_loader, device)[1]:.2%}")
