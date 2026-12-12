"""
Chapter 9 — PyTorch in the Wild
Topic 9: Fine-tuning a pretrained Transformer (BERT) for text classification

Book sections: "BERT", "FastBERT", "ULMFiT"

The idea behind ULMFiT, BERT and FastBERT is transfer learning for text
(Chapter 4 again): take a language model pretrained on huge amounts of text
and fine-tune it on your small labelled dataset. Here we fine-tune on the
Chapter 5 tweets.

Needs:   pip install transformers
Downloads the model on first run (distilbert ~ 260 MB; BERT-tiny ~ 17 MB).

Run:
    python 09_bert_text_classification.py                               # distilbert-base-uncased
    python 09_bert_text_classification.py --model google/bert_uncased_L-2_H-128_A-2   # tiny & fast
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Chapter_05_Text_Classification"))

import torch

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError:
    raise SystemExit("This script needs Hugging Face transformers:  pip install transformers")

from common import get_device, set_seed
from text_data import load_tweets

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="distilbert-base-uncased")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--limit", type=int, default=3000, help="number of tweets to use")
args = parser.parse_args()

set_seed(0)
device = get_device()
rows = load_tweets(limit=args.limit)
split = int(0.8 * len(rows))
train_rows, test_rows = rows[:split], rows[split:]

# --- 1. The tokenizer that matches the pretrained model -----------------------
tokenizer = AutoTokenizer.from_pretrained(args.model)
print("WordPiece tokens:", tokenizer.tokenize("I looooove this unbelievable song!"))

# --- 2. Pretrained body + a NEW, randomly initialised classification head -----
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)
print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")


def batches(data, size=32, shuffle=False):
    order = torch.randperm(len(data)).tolist() if shuffle else range(len(data))
    order = list(order)
    for i in range(0, len(order), size):
        chunk = [data[j] for j in order[i:i + size]]
        enc = tokenizer([t for t, _ in chunk], padding=True, truncation=True,
                        max_length=64, return_tensors="pt").to(device)
        yield enc, torch.tensor([y for _, y in chunk], device=device)


@torch.no_grad()
def accuracy(data):
    model.eval()
    correct = sum((model(**enc).logits.argmax(-1) == y).sum().item() for enc, y in batches(data, 64))
    return correct / len(data)


print(f"Accuracy BEFORE fine-tuning: {accuracy(test_rows):.2%} (random head)")

# --- 3. Fine-tune with a small learning rate (pretrained weights are good already)
# Big pretrained models need a gentle LR (5e-5); tiny ones (<20M params) learn better with 5e-4.
n_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5 if n_params > 20e6 else 5e-4)
for epoch in range(1, args.epochs + 1):
    model.train()
    for enc, labels in batches(train_rows, shuffle=True):
        optimizer.zero_grad()
        out = model(**enc, labels=labels)          # HF models compute the loss for you
        out.loss.backward()
        optimizer.step()
    print(f"epoch {epoch}: loss {out.loss.item():.3f}, test accuracy {accuracy(test_rows):.2%}")

# --- 4. Use it --------------------------------------------------------------
model.eval()
for text in ["what an amazing concert", "my phone is broken and i hate it"]:
    with torch.no_grad():
        probs = model(**tokenizer(text, return_tensors="pt").to(device)).logits.softmax(-1)[0]
    print(f"  {text!r:38s} -> {'Positive' if probs[1] > 0.5 else 'Negative'} ({probs.max():.0%})")

print("""
ULMFiT (fast.ai) pioneered this recipe with an LSTM language model:
  1. pretrain a language model on Wikipedia
  2. fine-tune the LANGUAGE MODEL on your domain's text
  3. fine-tune a classifier on top, unfreezing gradually with differential LRs
FastBERT/DistilBERT: smaller, faster versions of BERT for production.""")
