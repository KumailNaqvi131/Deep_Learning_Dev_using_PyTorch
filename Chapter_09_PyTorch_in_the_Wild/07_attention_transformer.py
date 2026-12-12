"""
Chapter 9 — PyTorch in the Wild
Topic 7: Attention and the Transformer, built from scratch

Book sections: "More Than Meets the Eye: The Transformer Architecture",
               "Paying Attention", "Attention Is All You Need"

Scaled dot-product attention:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
Every word looks at every other word and takes a weighted average of their
values. The weights say how relevant each word is to it.

Run:
    python 07_attention_transformer.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Chapter_05_Text_Classification"))   # reuse the tweet data

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import get_device, set_seed
from text_data import get_text_loaders

set_seed(0)


# --- 1. Scaled dot-product attention by hand ----------------------------------
def attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # [.., T, T] similarity of each pair
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))   # e.g. ignore padding
    weights = scores.softmax(dim=-1)                        # each row sums to 1
    return weights @ v, weights


words = ["the", "cat", "sat"]
x = torch.randn(1, 3, 8)                                    # 3 words, 8-dim embeddings
out, w = attention(x, x, x)
print("Self-attention weights (row = word looking, column = word looked at):")
for word, row in zip(words, w[0]):
    print(f"  {word:4s}", [round(v, 2) for v in row.tolist()])
print("output shape:", tuple(out.shape), "(same as input: each word becomes a weighted mix)")

# PyTorch's fused version gives the same answer
fused = F.scaled_dot_product_attention(x, x, x)
print("matches F.scaled_dot_product_attention:", torch.allclose(out, fused, atol=1e-6))

# --- 2. Multi-head attention ------------------------------------------------
mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
out, weights = mha(x, x, x)
print("\nnn.MultiheadAttention (2 heads): out", tuple(out.shape), "weights", tuple(weights.shape))


# --- 3. Positional encoding: attention has no notion of order on its own ------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)          # saved with the model, but not trained

    def forward(self, x):                       # x: [B, T, d_model]
        return x + self.pe[: x.size(1)]


# --- 4. A small Transformer classifier for the Chapter 5 tweets ----------------
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=64, heads=4, layers=2, num_classes=2, pad_index=0):
        super().__init__()
        self.pad_index = pad_index
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_index)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=128,
                                           dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, tokens, lengths=None):
        pad_mask = tokens == self.pad_index                  # True where padding
        h = self.encoder(self.pos(self.embed(tokens)), src_key_padding_mask=pad_mask)
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0)          # average over REAL tokens only
        pooled = h.sum(1) / (~pad_mask).sum(1, keepdim=True)
        return self.head(pooled)


device = get_device()
train_loader, val_loader, test_loader, vocab = get_text_loaders(batch_size=64)
model = TransformerClassifier(len(vocab), pad_index=vocab.pad_index).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
print(f"\nTransformer classifier: {sum(p.numel() for p in model.parameters()):,} parameters")

for epoch in range(1, 5):
    model.train()
    for tokens, lengths, labels in train_loader:
        tokens, labels = tokens.to(device), labels.to(device)
        optimizer.zero_grad()
        F.cross_entropy(model(tokens), labels).backward()
        optimizer.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for tokens, lengths, labels in val_loader:
            correct += (model(tokens.to(device)).argmax(1).cpu() == labels).sum().item()
            total += labels.size(0)
    print(f"epoch {epoch}: val accuracy {correct / total:.2%}")

print("\nBERT = a big Transformer ENCODER pretrained by filling in masked words.")
print("GPT-2 = a big Transformer DECODER pretrained by predicting the next word.")
