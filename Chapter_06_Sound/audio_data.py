"""
Audio data helpers for Chapter 6.

The book uses ESC-50: 2,000 five-second clips of environmental sounds in 50
classes (dog, rain, clock tick, ...). File names look like
    {fold}-{clip_id}-{take}-{target}.wav      e.g.  1-100032-A-0.wav
and the class index is the number before ".wav".

Offline default: we SYNTHESISE a mini "ESC-10"-style dataset with 10 classes
of sounds, saved as .wav files with the SAME naming scheme. To use the real
dataset:
    git clone https://github.com/karolpiczak/ESC-50
    python 03_audionet_1d_cnn.py --data ESC-50/audio --num-classes 50

WAV files are read with Python's built-in `wave` module, so this needs no
extra audio library (torchaudio.load now needs the separate torchcodec package).
"""

import math
import random
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio

from common.utils import DATA_ROOT

SAMPLE_RATE = 8000          # samples per second (ESC-50 itself is 44,100 Hz)
DURATION = 5                # seconds, like ESC-50
NUM_SAMPLES = SAMPLE_RATE * DURATION

CLASS_NAMES = ["hum", "whistle", "chirp_up", "chirp_down", "rain",
               "clock_tick", "siren", "bark", "bell", "engine"]


# ---------------------------------------------------------------------------
# WAV reading / writing (16-bit PCM)
# ---------------------------------------------------------------------------
def write_wav(path, waveform: torch.Tensor, sample_rate=SAMPLE_RATE):
    """waveform: float tensor in [-1, 1], shape [N] or [1, N]."""
    data = (waveform.flatten().clamp(-1, 1).numpy() * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(data.tobytes())


def read_wav(path):
    """Return (waveform [channels, N] float32 in [-1, 1], sample_rate)."""
    with wave.open(str(path), "rb") as f:
        sr, n, ch, width = f.getframerate(), f.getnframes(), f.getnchannels(), f.getsampwidth()
        raw = f.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        data = (data - 128) / 128
    else:
        data /= float(2 ** (8 * width - 1))
    return torch.from_numpy(data.reshape(-1, ch).T.copy()), sr


# ---------------------------------------------------------------------------
# Synthetic sounds
# ---------------------------------------------------------------------------
def synth_sound(label: int, rng: random.Random) -> torch.Tensor:
    t = torch.arange(NUM_SAMPLES) / SAMPLE_RATE
    g = torch.Generator().manual_seed(rng.randint(0, 2 ** 31))
    noise = lambda: torch.randn(NUM_SAMPLES, generator=g)
    f0 = rng.uniform(0.8, 1.25)                     # random pitch variation
    if label == 0:    # hum: low tone + harmonics
        f = 120 * f0
        x = sum(torch.sin(2 * math.pi * f * k * t) / k for k in range(1, 5))
    elif label == 1:  # whistle: pure high tone with slight vibrato
        x = torch.sin(2 * math.pi * 1800 * f0 * t + 3 * torch.sin(2 * math.pi * 5 * t))
    elif label in (2, 3):  # chirps: frequency sweeps up / down, repeated
        period = rng.uniform(0.4, 0.8)
        phase = (t % period) / period
        if label == 3:
            phase = 1 - phase
        freq = 300 + 2500 * phase * f0
        x = torch.sin(2 * math.pi * torch.cumsum(freq, 0) / SAMPLE_RATE)
    elif label == 4:  # rain: filtered noise
        x = torch.nn.functional.avg_pool1d(noise().view(1, 1, -1), 3, 1, 1).flatten()
    elif label == 5:  # clock tick: short clicks every ~0.5 s
        x = torch.zeros(NUM_SAMPLES)
        step = int(SAMPLE_RATE * rng.uniform(0.4, 0.6))
        for start in range(rng.randint(0, step), NUM_SAMPLES - 200, step):
            x[start:start + 200] = torch.sin(2 * math.pi * 2000 * t[:200]) * torch.exp(-t[:200] * 300)
    elif label == 6:  # siren: frequency slowly oscillating
        freq = 900 * f0 + 400 * torch.sin(2 * math.pi * rng.uniform(0.3, 0.8) * t)
        x = torch.sin(2 * math.pi * torch.cumsum(freq, 0) / SAMPLE_RATE)
    elif label == 7:  # bark: short harmonic bursts with fast decay
        x = torch.zeros(NUM_SAMPLES)
        for _ in range(rng.randint(3, 7)):
            start, length = rng.randint(0, NUM_SAMPLES - 2400), 2400
            tt = t[:length]
            burst = sum(torch.sin(2 * math.pi * 450 * f0 * k * tt) / k for k in range(1, 4))
            x[start:start + length] += burst * torch.exp(-tt * 25)
    elif label == 8:  # bell: inharmonic partials, long decay
        x = sum(torch.sin(2 * math.pi * 600 * f0 * r * t) for r in (1, 2.76, 5.4))
        x = x * torch.exp(-(t % rng.uniform(1.5, 2.5)) * 2)
    else:             # engine: low square-ish wave + rumble
        x = torch.sign(torch.sin(2 * math.pi * 60 * f0 * t)) * 0.5 + 0.3 * noise()
    x = x / (x.abs().max() + 1e-8)
    x = x * rng.uniform(0.3, 0.9) + noise() * rng.uniform(0.01, 0.08)   # gain + background noise
    return x.clamp(-1, 1)


def make_audio_dataset(root: Path = DATA_ROOT / "esc_synthetic", clips_per_class=40, seed=0) -> Path:
    """Write ESC-50-style files: {fold}-{clip}-A-{label}.wav  (folds 1..5)."""
    root = Path(root)
    if (root / ".complete").exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    print(f"[data] synthesising {clips_per_class * len(CLASS_NAMES)} audio clips into {root} ...")
    rng = random.Random(seed)
    for label in range(len(CLASS_NAMES)):
        for i in range(clips_per_class):
            fold = i % 5 + 1
            write_wav(root / f"{fold}-{label * 1000 + i}-A-{label}.wav", synth_sound(label, rng))
    (root / ".complete").touch()
    return root


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def label_from_filename(path: Path) -> int:
    return int(path.stem.split("-")[-1])


def fold_from_filename(path: Path) -> int:
    return int(path.stem.split("-")[0])


class ESC50(torch.utils.data.Dataset):
    """Raw waveform dataset: returns ([1, NUM_SAMPLES] waveform, label)."""

    def __init__(self, path, folds=(1, 2, 3, 4, 5), transform=None):
        self.files = sorted(f for f in Path(path).glob("*.wav") if fold_from_filename(f) in folds)
        self.labels = [label_from_filename(f) for f in self.files]
        self.transform = transform

    def load(self, index):
        waveform, sr = read_wav(self.files[index])
        waveform = waveform.mean(0, keepdim=True)               # stereo -> mono
        if sr != SAMPLE_RATE:                                   # e.g. real ESC-50 at 44.1 kHz
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        # pad / trim to a fixed length so clips stack into a batch
        if waveform.size(1) < NUM_SAMPLES:
            waveform = torch.nn.functional.pad(waveform, (0, NUM_SAMPLES - waveform.size(1)))
        return waveform[:, :NUM_SAMPLES]

    def __getitem__(self, index):
        x = self.load(index)
        if self.transform:
            x = self.transform(x)
        return x, self.labels[index]

    def __len__(self):
        return len(self.files)


class ESC50Mel(ESC50):
    """Returns a log-mel spectrogram [1, n_mels, frames] instead of the waveform."""

    def __init__(self, path, folds=(1, 2, 3, 4, 5), n_mels=64, spec_transform=None, wave_transform=None):
        super().__init__(path, folds, transform=wave_transform)
        self.mel = torchaudio.transforms.MelSpectrogram(SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=n_mels)
        self.to_db = torchaudio.transforms.AmplitudeToDB(top_db=80)
        self.spec_transform = spec_transform

    def __getitem__(self, index):
        x, label = super().__getitem__(index)
        spec = self.to_db(self.mel(x))                      # [1, n_mels, frames]
        spec = (spec - spec.mean()) / (spec.std() + 1e-6)   # normalise per clip
        if self.spec_transform:
            spec = self.spec_transform(spec)
        return spec, label


def get_audio_loaders(data=None, mel=False, batch_size=32, **kwargs):
    """Folds 1-3 train, fold 4 validation, fold 5 test (like the book's split)."""
    root = Path(data) if data else make_audio_dataset()
    cls = ESC50Mel if mel else ESC50
    train_kwargs = dict(kwargs)
    eval_kwargs = {k: v for k, v in kwargs.items() if k not in ("spec_transform", "wave_transform", "transform")}
    train_ds = cls(root, folds=(1, 2, 3), **train_kwargs)
    val_ds = cls(root, folds=(4,), **eval_kwargs)
    test_ds = cls(root, folds=(5,), **eval_kwargs)
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=sh, num_workers=2)
    return mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)
