"""
Chapter 6 — A Journey into Sound
Topic 4: Mel spectrograms (turning sound into an image)

Book section: "Mel Spectrograms"

  1. STFT: chop the clip into short overlapping windows and measure how much
     of each frequency is present in each window -> spectrogram [freq, time]
  2. Mel scale: squash frequencies the way human hearing does (we notice
     differences at low pitches more than at high pitches)
  3. Decibels: take the log, because loudness is perceived logarithmically

Result: a 2D "picture" of the sound, ready for image CNNs.

Run:
    python 04_mel_spectrograms.py
    -> outputs/mel_spectrograms.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torchaudio
from PIL import Image

from audio_data import CLASS_NAMES, ESC50, SAMPLE_RATE, make_audio_dataset
from common import outputs_dir

OUT = outputs_dir(__file__)
dataset = ESC50(make_audio_dataset())
waveform, label = dataset[0]
print(f"Waveform {tuple(waveform.shape)}, class {CLASS_NAMES[label]}")

# --- 1. Plain spectrogram (STFT magnitude) ------------------------------------
spec = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=256)(waveform)
print("Spectrogram          :", tuple(spec.shape), "-> [channel, n_fft/2+1 freqs, time frames]")

# --- 2. Mel spectrogram -------------------------------------------------------
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=64)
mel = mel_transform(waveform)
print("Mel spectrogram      :", tuple(mel.shape), "-> 513 frequencies squashed into 64 mel bands")

# --- 3. Decibels (log scale) --------------------------------------------------
mel_db = torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)
print(f"Log-mel (dB)         : range {mel_db.min():.1f} to {mel_db.max():.1f} dB")

# Mel scale formula: mel = 2595 * log10(1 + f / 700)
for f in (100, 1000, 3000):
    print(f"  {f:5d} Hz -> {2595 * torch.log10(torch.tensor(1 + f / 700)):.0f} mel")


# --- 4. Save one spectrogram image per class -----------------------------------
def to_image(spec_db, height=128):
    """Map dB values to a simple blue->yellow colour scale, low freqs at the bottom."""
    s = spec_db[0]
    s = (s - s.min()) / (s.max() - s.min() + 1e-8)
    s = s.flip(0)                                              # low frequencies at the bottom
    rgb = torch.stack([s, s ** 0.5 * 0.9, 1 - s], dim=-1)      # tiny hand-made colormap
    img = Image.fromarray((rgb.numpy() * 255).astype("uint8"))
    return img.resize((img.width, height))


seen, tiles = set(), []
for i in range(len(dataset)):
    if dataset.labels[i] in seen:
        continue
    seen.add(dataset.labels[i])
    w, lbl = dataset[i]
    tiles.append((lbl, to_image(torchaudio.transforms.AmplitudeToDB()(mel_transform(w)))))
tiles.sort()
W, H = tiles[0][1].size
sheet = Image.new("RGB", (W * 2, H * 5), "white")
for k, (lbl, img) in enumerate(tiles):
    sheet.paste(img, ((k % 2) * W, (k // 2) * H))
sheet.save(OUT / "mel_spectrograms.png")
print("\nOne log-mel spectrogram per class (row by row):",
      ", ".join(CLASS_NAMES[l] for l, _ in tiles))
print("Saved ->", OUT / "mel_spectrograms.png")
