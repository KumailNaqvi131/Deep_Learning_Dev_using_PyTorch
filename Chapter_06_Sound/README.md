# Chapter 6: A Journey into Sound

This chapter classifies environmental sounds, first with a 1D CNN on the raw waveform, then with a pretrained ResNet on mel spectrograms. It also covers audio augmentation and SpecAugment.

> **Data:** the book uses ESC-50, about 600 MB from GitHub. By default, `audio_data.py` synthesises a 10-class mini dataset (hum, whistle, chirp up and down, rain, clock tick, siren, bark, bell, engine) as `.wav` files with ESC-50's naming scheme (`{fold}-{id}-A-{label}.wav`) in `data/esc_synthetic/`. To use the real ESC-50:
> ```bash
> git clone https://github.com/karolpiczak/ESC-50
> python 03_audionet_1d_cnn.py --data ESC-50/audio --num-classes 50
> ```
> WAV files are read with Python's built-in `wave` module, so no `librosa` or `torchcodec` is needed.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Waveforms, sample rate, Nyquist, writing and reading WAV files | Sound, Playing Audio in Jupyter | `01_sound_basics.py` |
| 2 | ESC-50 file naming, folds, a custom `Dataset` for audio | Obtaining the Dataset, Exploring ESC-50, Building an ESC-50 Dataset | `02_explore_dataset.py` |
| 3 | `AudioNet`: a 1D CNN (Conv1d, BatchNorm1d, MaxPool1d) on raw audio | A CNN Model for ESC-50 | `03_audionet_1d_cnn.py` |
| 4 | STFT, then mel scale, then decibels; spectrogram images | Mel Spectrograms | `04_mel_spectrograms.py` |
| 5 | `SpecResNet`: pretrained ResNet on spectrograms | A Wild ResNet Appears | `05_spectrogram_resnet.py` |
| 6 | Waveform augmentation: gain, shift, noise, speed, fade | Audio Data Augmentation, SoX Effect Chains | `06_audio_augmentation.py` |
| 7 | SpecAugment: `FrequencyMask` and `TimeMask`, plus training with them | SpecAugment | `07_specaugment.py` |
| | Shared data code: synthesis, WAV I/O, `ESC50` and `ESC50Mel` datasets | | `audio_data.py` |

## Run

```bash
cd Chapter_06_Sound
python 01_sound_basics.py
python 02_explore_dataset.py
python 03_audionet_1d_cnn.py --epochs 15
python 04_mel_spectrograms.py
python 05_spectrogram_resnet.py --epochs 5
python 06_audio_augmentation.py
python 07_specaugment.py --epochs 5
```

## Changes from the book
- The book's `AvgPool1d(30)` only works for one input length. This version uses `AdaptiveAvgPool1d(1)`.
- The book precomputes spectrogram PNGs with librosa. Here the spectrograms are computed as tensors with `torchaudio.transforms.MelSpectrogram`, which is faster and doesn't use the disk.
- torchaudio's SoX effects API was removed, so the waveform effects are written as small transform classes.
