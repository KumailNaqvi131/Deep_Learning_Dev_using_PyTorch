"""
Chapter 3 — Convolutional Neural Networks
Topic 3: A history of CNN architectures, and using them from torchvision

Book sections: "History of CNN Architectures" (AlexNet, Inception/GoogLeNet,
VGG, ResNet, ...), "Using Pretrained Models in PyTorch",
"Examining a Model's Structure", "Which Model Should You Use?"

Run:
    python 03_famous_architectures.py               # no downloads, random weights
    python 03_famous_architectures.py --pretrained  # downloads ResNet-18 ImageNet weights (~45 MB)
"""

import argparse
import time

import torch
import torch.nn as nn
from torchvision import models

parser = argparse.ArgumentParser()
parser.add_argument("--pretrained", action="store_true",
                    help="download ImageNet weights for ResNet-18 and classify a test image")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. The famous architectures: size and speed ------------------------------
# weights=None -> random weights, no download. Same architecture either way.
architectures = {
    "AlexNet (2012)": lambda: models.alexnet(weights=None),
    "VGG-16 (2014)": lambda: models.vgg16(weights=None),
    "GoogLeNet/Inception (2014)": lambda: models.googlenet(weights=None, aux_logits=False, init_weights=False),
    "ResNet-18 (2015)": lambda: models.resnet18(weights=None),
    "ResNet-50 (2015)": lambda: models.resnet50(weights=None),
    "DenseNet-121 (2016)": lambda: models.densenet121(weights=None),
    "MobileNetV2 (2018)": lambda: models.mobilenet_v2(weights=None),
    "EfficientNet-B0 (2019)": lambda: models.efficientnet_b0(weights=None),
}

x = torch.rand(8, 3, 224, 224, device=device)
print(f"{'Model':28s} {'Params':>12s} {'Forward (8 imgs)':>18s}")
for name, build in architectures.items():
    model = build().to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        model(x)                                  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    print(f"{name:28s} {params:12,d} {ms:15.1f} ms   -> output {tuple(out.shape)}")
    del model

# --- 2. Examining a model's structure ----------------------------------------
resnet = models.resnet18(weights=None)
print("\nTop-level children of ResNet-18:")
for name, child in resnet.named_children():
    print(f"  {name:8s} {child.__class__.__name__}")

print("\nThe final classifier layer:", resnet.fc)
print("The first block of layer1:\n", resnet.layer1[0])

# A ResNet block's key idea: output = F(x) + x  (the "skip connection")
block = resnet.layer1[0]
inp = torch.rand(1, 64, 56, 56)
print("Residual block keeps the shape:", tuple(inp.shape), "->", tuple(block(inp).shape))

# --- 3. Loading pretrained weights (optional download) ------------------------
if args.pretrained:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    resnet = models.resnet18(weights=weights).to(device).eval()
    preprocess = weights.transforms()          # the exact resize/normalise used in training
    print("\nPretrained transforms:", preprocess)

    # Classify a synthetic "cat" from our dataset
    import random, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common import draw_cat
    img = draw_cat(random.Random(3), 224)
    with torch.no_grad():
        probs = resnet(preprocess(img).unsqueeze(0).to(device)).softmax(1)[0]
    top5 = probs.topk(5)
    print("Top-5 ImageNet guesses for a cartoon cat:")
    for p, idx in zip(top5.values, top5.indices):
        print(f"  {weights.meta['categories'][idx]:25s} {p:.1%}")
else:
    print("\n(Run with --pretrained to download ImageNet weights and classify an image.)")

print("""
Which model should you use? (book's advice)
  * Start with a ResNet (ResNet-18/34 for quick experiments, ResNet-50 for accuracy).
  * Need it small / on a phone? MobileNet or EfficientNet.
  * Always start from PRETRAINED weights when you can (see Chapter 4).
""")
