"""
Chapter 5 — Text Classification
Topic 2: Embeddings (turning words into vectors)

Book section: "Embeddings"

One-hot vectors are huge (vocab-sized) and say nothing about meaning:
"cat" and "kitten" are as different as "cat" and "carburettor".
An embedding maps each word index to a small DENSE vector that is LEARNED,
so words used in similar ways end up close together.

Run:
    python 02_embeddings.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

vocab = ["<pad>", "<unk>", "cat", "kitten", "dog", "puppy", "car", "truck"]
stoi = {w: i for i, w in enumerate(vocab)}

# --- 1. One-hot encoding --------------------------------------------------
one_hot = F.one_hot(torch.tensor([stoi["cat"], stoi["kitten"]]), num_classes=len(vocab))
print("One-hot 'cat'   :", one_hot[0].tolist())
print("One-hot 'kitten':", one_hot[1].tolist())
print("Dot product (similarity):", (one_hot[0] * one_hot[1]).sum().item(), "<- always 0!")

# --- 2. nn.Embedding: a lookup table --------------------------------------
embedding = nn.Embedding(num_embeddings=len(vocab), embedding_dim=4, padding_idx=0)
print("\nEmbedding weight matrix shape:", tuple(embedding.weight.shape), "-> one row per word")
print("Row for <pad> (padding_idx) is all zeros:", embedding.weight[0].tolist())

sentence = torch.tensor([[stoi["cat"], stoi["dog"], stoi["<pad>"]]])   # [batch=1, seq=3]
vectors = embedding(sentence)
print("Input indices", tuple(sentence.shape), "-> vectors", tuple(vectors.shape))
print("It is literally row selection:", torch.equal(vectors[0, 0], embedding.weight[stoi['cat']]))


# --- 3. Learn embeddings so that similar words get close -----------------
# Toy task: predict each word's category (animal=0 / vehicle=1).
labels = {"cat": 0, "kitten": 0, "dog": 0, "puppy": 0, "car": 1, "truck": 1}
words = torch.tensor([stoi[w] for w in labels])
targets = torch.tensor(list(labels.values()))
model = nn.Sequential(nn.Embedding(len(vocab), 4), nn.Linear(4, 2))
opt = torch.optim.Adam(model.parameters(), lr=0.1)


def similarity(a, b):
    emb = model[0].weight
    return F.cosine_similarity(emb[stoi[a]], emb[stoi[b]], dim=0).item()


print(f"\nBEFORE training: cos(cat, kitten)={similarity('cat', 'kitten'):+.2f}  "
      f"cos(cat, truck)={similarity('cat', 'truck'):+.2f}")
for _ in range(100):
    opt.zero_grad()
    loss = F.cross_entropy(model(words), targets)
    loss.backward()
    opt.step()
print(f"AFTER  training: cos(cat, kitten)={similarity('cat', 'kitten'):+.2f}  "
      f"cos(cat, truck)={similarity('cat', 'truck'):+.2f}")
print("-> words used the same way moved together in embedding space.")

# --- 4. Using pretrained vectors (GloVe / word2vec) ---------------------
# torchtext used to download GloVe for you. Today you can load any matrix:
pretrained = torch.randn(len(vocab), 4)          # pretend these came from GloVe
frozen = nn.Embedding.from_pretrained(pretrained, freeze=True, padding_idx=0)
print("\nnn.Embedding.from_pretrained(..., freeze=True) -> requires_grad =",
      frozen.weight.requires_grad)
