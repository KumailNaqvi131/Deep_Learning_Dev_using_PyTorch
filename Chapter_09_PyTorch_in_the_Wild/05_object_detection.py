"""
Chapter 9 — PyTorch in the Wild
Topic 5: Object detection (bounding boxes, IoU, NMS, Faster R-CNN, Mask R-CNN)

Book sections: "Further Adventures in Image Detection", "Object Detection",
               "Faster R-CNN and Mask R-CNN"

Classification says WHAT is in the image. Detection also says WHERE:
a list of boxes [x1, y1, x2, y2], each with a label and a score.

Run:
    python 05_object_detection.py               # offline: concepts + model structure
    python 05_object_detection.py --pretrained  # downloads COCO Faster R-CNN (~160 MB) and detects
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, ImageDraw
from torchvision import models
from torchvision.ops import box_iou, nms
from torchvision.transforms import functional as TF

from common import draw_cat, outputs_dir

OUT = outputs_dir(__file__)
parser = argparse.ArgumentParser()
parser.add_argument("--pretrained", action="store_true")
args = parser.parse_args()

# --- 1. Intersection over Union: how much do two boxes overlap? --------------
truth = torch.tensor([[10., 10., 60., 60.]])
preds = torch.tensor([[12., 12., 58., 62.],      # great
                      [30., 30., 80., 80.],      # partial
                      [70., 70., 90., 90.]])     # miss
print("IoU of 3 predicted boxes with the true box:",
      [round(v, 2) for v in box_iou(preds, truth).flatten().tolist()])
print("(A detection usually counts as correct when IoU >= 0.5)")

# --- 2. Non-maximum suppression: remove duplicate boxes ----------------------
boxes = torch.tensor([[10., 10., 60., 60.], [12., 11., 61., 59.], [100., 100., 150., 150.]])
scores = torch.tensor([0.9, 0.8, 0.7])
keep = nms(boxes, scores, iou_threshold=0.5)
print("\nNMS keeps boxes", keep.tolist(), "-> the 0.8 box overlapped the 0.9 box and was dropped")

# --- 3. Faster R-CNN: model structure and input/output format --------------
weights = models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if args.pretrained else None
detector = models.detection.fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None).eval()
print("\nFaster R-CNN parts:", [n for n, _ in detector.named_children()])
print("  transform   -> resizes and normalises the images for you")
print("  backbone    -> ResNet-50 + Feature Pyramid Network (features at several scales)")
print("  rpn         -> Region Proposal Network: 'there might be an object here'")
print("  roi_heads   -> classify each proposal and refine its box")

img = draw_cat(random.Random(5), 256)
with torch.no_grad():
    # Input: a LIST of [3, H, W] tensors in 0..1 (images may have different sizes)
    out = detector([TF.to_tensor(img)])[0]
print("\nOutput is a dict per image:", {k: tuple(v.shape) for k, v in out.items()})

if args.pretrained:
    categories = weights.meta["categories"]
    draw = ImageDraw.Draw(img)
    for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
        if score < 0.3:
            continue
        draw.rectangle(box.tolist(), outline="red", width=2)
        draw.text((box[0] + 2, box[1] + 2), f"{categories[label]} {score:.2f}", fill="red")
        print(f"  {categories[label]:12s} score {score:.2f} box {[round(v) for v in box.tolist()]}")
    img.save(OUT / "detection.png")
    print("Saved ->", OUT / "detection.png", "(it's a cartoon, so COCO 'cat' may or may not fire!)")
else:
    print("(random weights -> boxes are meaningless; use --pretrained for real detections)")

print("""
Mask R-CNN = Faster R-CNN + a small head that predicts a pixel MASK per object:
    models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")  -> adds out["masks"]
Training on your own data: replace the box predictor head, e.g.
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    detector.roi_heads.box_predictor = FastRCNNPredictor(1024, num_classes)
""")
