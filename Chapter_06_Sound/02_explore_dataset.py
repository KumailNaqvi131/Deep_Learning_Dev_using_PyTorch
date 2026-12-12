"""
Chapter 6 — A Journey into Sound
Topic 2: Obtaining and exploring an ESC-50-style dataset

Book sections: "Obtaining the Dataset", "Exploring ESC-50",
               "Building an ESC-50 Dataset"

Run:
    python 02_explore_dataset.py
    python 02_explore_dataset.py --data path/to/ESC-50/audio
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from audio_data import (CLASS_NAMES, ESC50, fold_from_filename, label_from_filename,
                        make_audio_dataset)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=None)
args = parser.parse_args()

root = Path(args.data) if args.data else make_audio_dataset()
files = sorted(root.glob("*.wav"))
print(f"{len(files)} .wav files in {root}")
print("Example names:", [f.name for f in files[:3]])

# --- 1. The label and fold are encoded in the filename -----------------------
f = files[0]
print(f"\n{f.name}: fold = {fold_from_filename(f)}, label = {label_from_filename(f)}")
print("Clips per class:", dict(sorted(Counter(label_from_filename(f) for f in files).items())))
print("Clips per fold :", dict(sorted(Counter(fold_from_filename(f) for f in files).items())))
if not args.data:
    print("Class names    :", CLASS_NAMES)

# --- 2. A PyTorch Dataset (the book's ESC50 class) ---------------------------
#   __init__    : list the files and their labels
#   __getitem__ : load one file -> (tensor, label)
#   __len__     : how many files
train_ds = ESC50(root, folds=(1, 2, 3))
val_ds = ESC50(root, folds=(4,))
test_ds = ESC50(root, folds=(5,))
print(f"\nSplit by fold -> train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")
print("(Splitting by fold keeps recordings of the same source together, avoiding leaks.)")

waveform, label = train_ds[0]
print(f"\nOne item: waveform {tuple(waveform.shape)} [channels, samples], label {label}")
print(f"  min {waveform.min():.2f}, max {waveform.max():.2f}, mean {waveform.mean():.4f}")

loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)
batch, labels = next(iter(loader))
print("One batch:", tuple(batch.shape), "->  [batch, channels, samples]; labels", labels.tolist())
