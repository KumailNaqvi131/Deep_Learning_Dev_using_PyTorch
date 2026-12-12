"""
Chapter 6 — A Journey into Sound
Topic 6: Audio data augmentation on the waveform

Book sections: "Audio Data Augmentation", "torchaudio Transforms",
               "SoX Effect Chains"

Like image transforms, these are applied on the fly to training clips:
  * random volume (gain)        * random time shift (roll)
  * added background noise      * pitch / speed change (resampling)
  * random fade in/out

(The book uses torchaudio's SoX effect chains. That API was removed in recent
torchaudio, so the same effects are written here as small transform classes.)

Run:
    python 06_audio_augmentation.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torchaudio
from torchvision import transforms   # Compose works for ANY callables, not just images

from audio_data import ESC50, NUM_SAMPLES, SAMPLE_RATE, make_audio_dataset, write_wav
from common import outputs_dir

OUT = outputs_dir(__file__)
random.seed(0)
torch.manual_seed(0)


class RandomGain:
    def __init__(self, low=0.5, high=1.5):
        self.low, self.high = low, high

    def __call__(self, x):
        return (x * random.uniform(self.low, self.high)).clamp(-1, 1)

    def __repr__(self):
        return f"RandomGain({self.low}, {self.high})"


class RandomTimeShift:
    """Roll the clip in time (what wraps off the end comes back at the start)."""
    def __init__(self, max_fraction=0.5):
        self.max_fraction = max_fraction

    def __call__(self, x):
        shift = int(random.uniform(-self.max_fraction, self.max_fraction) * x.size(-1))
        return torch.roll(x, shifts=shift, dims=-1)

    def __repr__(self):
        return f"RandomTimeShift({self.max_fraction})"


class RandomNoise:
    def __init__(self, max_level=0.05):
        self.max_level = max_level

    def __call__(self, x):
        return (x + torch.randn_like(x) * random.uniform(0, self.max_level)).clamp(-1, 1)

    def __repr__(self):
        return f"RandomNoise({self.max_level})"


class RandomSpeed:
    """Speed up / slow down (changes pitch too) by resampling, then fix the length."""
    def __init__(self, low=0.8, high=1.2):
        self.low, self.high = low, high

    def __call__(self, x):
        factor = random.uniform(self.low, self.high)
        new_sr = int(SAMPLE_RATE / factor)
        y = torchaudio.functional.resample(x, SAMPLE_RATE, new_sr)
        if y.size(-1) < NUM_SAMPLES:
            y = torch.nn.functional.pad(y, (0, NUM_SAMPLES - y.size(-1)))
        return y[..., :NUM_SAMPLES]

    def __repr__(self):
        return f"RandomSpeed({self.low}, {self.high})"


class RandomFade:
    def __call__(self, x):
        fade = torchaudio.transforms.Fade(fade_in_len=random.randint(0, NUM_SAMPLES // 4),
                                          fade_out_len=random.randint(0, NUM_SAMPLES // 4))
        return fade(x)

    def __repr__(self):
        return "RandomFade()"


audio_transforms = transforms.Compose([
    transforms.RandomApply([RandomSpeed()], p=0.5),
    RandomTimeShift(0.3),
    RandomGain(),
    RandomNoise(0.03),
    transforms.RandomApply([RandomFade()], p=0.3),
])
print(audio_transforms)

dataset = ESC50(make_audio_dataset())
clean, label = dataset[0]
write_wav(OUT / "aug_0_original.wav", clean)
for i in range(1, 4):
    augmented = audio_transforms(clean)
    write_wav(OUT / f"aug_{i}.wav", augmented)
    print(f"augmented copy {i}: shape {tuple(augmented.shape)}, "
          f"RMS {augmented.pow(2).mean().sqrt():.3f} (original {clean.pow(2).mean().sqrt():.3f})")
print("\nListen to outputs/aug_*.wav to hear the differences.")

# Using it: pass the pipeline to the dataset, for TRAINING data only
augmented_train = ESC50(make_audio_dataset(), folds=(1, 2, 3), transform=audio_transforms)
x, y = augmented_train[0]
print("Training dataset with augmentation ->", tuple(x.shape), "label", y)
