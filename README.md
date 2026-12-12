# Programming PyTorch for Deep Learning: Chapter-by-Chapter Code

Runnable, commented Python scripts for every concept in **_Programming PyTorch for Deep Learning: Creating and Deploying Deep Learning Applications_** by Ian Pointer (O'Reilly, 2019).

The code is written for deep learning students, professionals and self-learners:
- **One concept per file**, numbered in reading order: `01_...py`, `02_...py`, and so on.
- **Each script runs by itself** with `python <file>.py`. No Jupyter needed.
- **No large downloads by default.** Small synthetic datasets (cartoon cats and fish, tweets, sound clips) are generated automatically in `data/`, in the same format as the book's real datasets. Pass `--data` or `--csv` to use the real ones.
- **Updated for current PyTorch (2.x).** Book code that no longer runs (torchtext `Field`, SoX effects, a few typos) has been rewritten, and each chapter README lists the changes.
- **GPU when available.** Every script uses CUDA (or Apple MPS) if present and falls back to the CPU.

## Setup

```bash
# with conda (recommended)
conda create -n pytorch-book python=3.11 -y
conda activate pytorch-book
pip install -r requirements.txt
```

For NVIDIA GPU builds of PyTorch, use the install command from https://pytorch.org/get-started/locally/.

Check the setup:
```bash
python Chapter_01_Getting_Started/01_check_setup.py
```

## Chapters

| Chapter | Folder | What you'll code |
|---|---|---|
| 1. Getting Started with PyTorch | [Chapter_01_Getting_Started](Chapter_01_Getting_Started/) | GPU check, tensors, tensor operations, broadcasting, autograd |
| 2. Image Classification with PyTorch | [Chapter_02_Image_Classification](Chapter_02_Image_Classification/) | Datasets and DataLoaders, SimpleNet, loss and optimizers, training loop, prediction, saving |
| 3. Convolutional Neural Networks | [Chapter_03_Convolutional_Neural_Networks](Chapter_03_Convolutional_Neural_Networks/) | Convolutions, pooling, dropout, CNNNet, famous architectures, BatchNorm |
| 4. Transfer Learning and Other Tricks | [Chapter_04_Transfer_Learning](Chapter_04_Transfer_Learning/) | ResNet transfer learning, LR finder, differential LRs, augmentation, custom transforms, ensembles |
| 5. Text Classification | [Chapter_05_Text_Classification](Chapter_05_Text_Classification/) | RNN, LSTM, GRU, embeddings, vocab and batching, LSTM tweet classifier, text augmentation |
| 6. A Journey into Sound | [Chapter_06_Sound](Chapter_06_Sound/) | Waveforms, ESC-50 dataset, 1D CNN, mel spectrograms, SpecResNet, audio augmentation, SpecAugment |
| 7. Debugging PyTorch Models | [Chapter_07_Debugging](Chapter_07_Debugging/) | TensorBoard, hooks, class activation maps, profiling and flame graphs, GPU memory, gradient checkpointing |
| 8. PyTorch in Production | [Chapter_08_Production](Chapter_08_Production/) | Flask API, Docker, Kubernetes, TorchScript tracing and scripting, torch.export, libTorch (C++) |
| 9. PyTorch in the Wild | [Chapter_09_PyTorch_in_the_Wild](Chapter_09_PyTorch_in_the_Wild/) | mixup, label smoothing, super-resolution, GANs, object detection, adversarial attacks, Transformers, GPT-2, BERT |

Each chapter folder has a `README.md` listing its topics, the matching book sections, and the run commands.

## Folder layout

```
Programming_PyTorch_for_Deep_Learning/
├── README.md            <- you are here
├── requirements.txt
├── run_all.py           <- runs every script as a smoke test
├── common/              <- small shared helpers (device, cats/fish data, train loop)
├── data/                <- generated automatically on first use
└── Chapter_XX_.../
    ├── README.md        <- topics + how to run
    ├── 01_topic.py      <- one concept per file
    ├── ...
    └── outputs/         <- images, plots and saved models written by the scripts
```

## How to study with this repo
1. Read a section of the book.
2. Open the matching `.py` file. The docstring at the top names the book section, and the comments explain each step.
3. Run it, then change something (learning rate, layer sizes, epochs) and run it again.

Run everything at once (it takes a few minutes on a GPU):
```bash
python run_all.py          # or: python run_all.py 4   (only Chapter 4)
```

## License and credits

This is an unofficial study companion. It is not affiliated with, or endorsed by, the author or O'Reilly Media. Please [buy the book](https://www.oreilly.com/library/view/programming-pytorch-for/9781492045342/) to study it; this repository contains none of its text or figures.

- **All code in this folder** is released under the [MIT License](LICENSE).
- **Original code** (synthetic datasets, helpers, PyTorch 2.x updates, demo scripts, READMEs): © 2026 Kumail Naqvi.
- **Code adapted from the book's listings** (for example `CNNNet`, `AudioNet`, `find_lr`, `FrequencyMask`/`TimeMask`, `LabelSmoothingCrossEntropyLoss`, `ModelToBreak`): © 2019 Ian Pointer, from the book's official repository [falloutdurham/beginners-pytorch-deep-learning](https://github.com/falloutdurham/beginners-pytorch-deep-learning), which is also MIT-licensed.
- **Datasets and pretrained weights** are not included; the scripts download them only on request, under their own terms.

If you are a rights holder and want something changed or removed, please open an issue.
