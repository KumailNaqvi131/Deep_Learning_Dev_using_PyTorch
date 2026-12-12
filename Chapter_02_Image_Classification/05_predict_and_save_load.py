"""
Chapter 2 — Image Classification with PyTorch
Topic 5: Making predictions and saving / loading models

Book sections: "Making Predictions", "Model Saving"

  * One image -> transforms -> unsqueeze(0) (batch of 1) -> model -> argmax
  * torch.save(model.state_dict())  : saves only the weights (recommended)
  * torch.save(model)               : pickles the whole model (fragile)

Run (after 04_training_loop.py, or it trains a quick model first):
    python 05_predict_and_save_load.py
    python 05_predict_and_save_load.py --image path/to/picture.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from common import (CLASSES, IMAGENET_MEAN, IMAGENET_STD, get_device,
                    get_image_loaders, make_image_dataset, outputs_dir, train)
from simplenet import SimpleNet

OUT = outputs_dir(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--image", type=str, default=None, help="image file to classify")
args = parser.parse_args()

device = get_device()
weights_path = OUT / "simplenet.pth"

# --- 1. Get a trained model -----------------------------------------------
if not weights_path.exists():
    print("No saved weights yet - training a quick model for 5 epochs first...")
    tl, vl, _ = get_image_loaders(image_size=64)
    m = SimpleNet().to(device)
    train(m, torch.optim.Adam(m.parameters(), lr=1e-3), nn.CrossEntropyLoss(), tl, vl, 5, device)
    torch.save(m.state_dict(), weights_path)

# --- 2. Loading weights: create the model, then load the state_dict --------
simplenet = SimpleNet()
simplenet.load_state_dict(torch.load(weights_path, map_location="cpu"))
simplenet.to(device).eval()            # ALWAYS call eval() before predicting
print("Loaded weights from", weights_path)
print("state_dict keys:", list(simplenet.state_dict().keys()))

# --- 3. Predict a single image ---------------------------------------------
img_transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict(path):
    img = Image.open(path).convert("RGB")       # convert() handles PNG alpha / greyscale
    tensor = img_transforms(img).unsqueeze(0)   # [3,64,64] -> [1,3,64,64]
    with torch.no_grad():
        probs = torch.softmax(simplenet(tensor.to(device)), dim=1)[0]
    idx = probs.argmax().item()
    return CLASSES[idx], probs[idx].item()


if args.image:
    images = [Path(args.image)]
else:  # a few test images from each class
    test_dir = make_image_dataset() / "test"
    images = sorted((test_dir / "cat").glob("*.png"))[:3] + sorted((test_dir / "fish").glob("*.png"))[:3]

print("\nPredictions:")
for path in images:
    label, confidence = predict(path)
    print(f"  {path.parent.name}/{path.name:15s} -> {label:4s} ({confidence:.1%} sure)")

# --- 4. Two ways of saving -------------------------------------------------
# a) weights only (recommended): needs the class definition to load again
torch.save(simplenet.state_dict(), OUT / "simplenet_weights.pth")
# b) the whole model object: convenient but breaks if you rename/move code
torch.save(simplenet, OUT / "simplenet_full.pth")
whole = torch.load(OUT / "simplenet_full.pth", weights_only=False)  # weights_only=False needed for full models
print("\nLoaded full model type:", type(whole).__name__)
print("Saved:", OUT / "simplenet_weights.pth", "and", OUT / "simplenet_full.pth")
