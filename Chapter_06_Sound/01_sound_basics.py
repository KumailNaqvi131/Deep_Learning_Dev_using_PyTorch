"""
Chapter 6 — A Journey into Sound
Topic 1: Sound as numbers (waveforms, sample rate, playing audio)

Book sections: "Sound" (intro), "Playing Audio in Jupyter"

A sound is air pressure changing over time. A microphone measures it many
thousands of times per second (the SAMPLE RATE), so a sound clip is simply a
1D tensor of numbers between -1 and 1.

Run:
    python 01_sound_basics.py
    -> writes .wav files to outputs/ that you can play with any audio player
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from audio_data import CLASS_NAMES, read_wav, synth_sound, write_wav
from common import outputs_dir, try_import_matplotlib

OUT = outputs_dir(__file__)
sr = 8000                                 # 8,000 samples per second

# --- 1. A sine wave: the simplest sound -------------------------------------
duration = 2.0
t = torch.arange(int(sr * duration)) / sr  # time of each sample, in seconds
frequency = 440                            # Hz (the note A4)
sine = 0.5 * torch.sin(2 * math.pi * frequency * t)
print(f"2 seconds at {sr} Hz -> tensor shape {tuple(sine.shape)}")
print("first 8 samples:", [round(v, 3) for v in sine[:8].tolist()])
write_wav(OUT / "sine_440hz.wav", sine, sr)

# --- 2. Read it back ----------------------------------------------------------
waveform, sample_rate = read_wav(OUT / "sine_440hz.wav")
print(f"read back: shape {tuple(waveform.shape)} = [channels, samples], sample_rate {sample_rate}")

# --- 3. Nyquist: you can only capture frequencies below sample_rate / 2 -------
t64 = torch.arange(len(t), dtype=torch.float64) / sr   # float64: float32 loses precision at big angles
alias = torch.sin(2 * math.pi * 7000 * t64)  # 7000 Hz sampled at 8000 Hz...
fake = torch.sin(2 * math.pi * -1000 * t64)  # ...is indistinguishable from 1000 Hz (inverted)
print("\nNyquist limit:", sr // 2, "Hz")
print("7000 Hz and -1000 Hz sampled at 8 kHz are identical:",
      torch.allclose(alias, fake, atol=1e-3))

# --- 4. Mixing sounds = adding tensors ---------------------------------------
chord = sum(torch.sin(2 * math.pi * f * t) for f in (261.6, 329.6, 392.0)) / 3  # C major
write_wav(OUT / "c_major_chord.wav", chord, sr)

# --- 5. Save one example of every class in our dataset -------------------
import random
rng = random.Random(0)
for label, name in enumerate(CLASS_NAMES):
    write_wav(OUT / f"example_{label}_{name}.wav", synth_sound(label, rng))
print("\nWrote example clips for every class to", OUT)

print("""
Playing audio in Jupyter (as the book does):
    import IPython.display as display
    display.Audio('outputs/sine_440hz.wav')
""")

plt = try_import_matplotlib()
if plt:
    fig, axes = plt.subplots(2, 1, figsize=(8, 4))
    axes[0].plot(t[:200], sine[:200])
    axes[0].set_title("440 Hz sine wave (first 25 ms)")
    axes[1].plot(t[:400], chord[:400])
    axes[1].set_title("C major chord (first 50 ms)")
    plt.tight_layout()
    plt.savefig(OUT / "waveforms.png", dpi=100)
    print("Plot saved ->", OUT / "waveforms.png")
