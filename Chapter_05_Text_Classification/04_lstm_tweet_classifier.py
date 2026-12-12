"""
Chapter 5 — Text Classification
Topic 4: An LSTM tweet sentiment classifier

Book sections: "Creating Our Model", "Updating the Training Loop",
               "Classifying Tweets"

Model:  word ids -> Embedding -> LSTM -> last hidden state -> Linear -> 2 scores

Run:
    python 04_lstm_tweet_classifier.py
    python 04_lstm_tweet_classifier.py --csv training.1600000.processed.noemoticon.csv --limit 200000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from common import get_device, outputs_dir, set_seed
from text_data import get_text_loaders, tokenize

OUT = outputs_dir(__file__)


class OurFirstLSTM(nn.Module):
    def __init__(self, hidden_size, embedding_dim, vocab_size, pad_index=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_index)
        self.encoder = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size,
                               num_layers=1, batch_first=True)
        self.predictor = nn.Linear(hidden_size, 2)

    def forward(self, seq, lengths):
        embedded = self.embedding(seq)                       # [B, T] -> [B, T, E]
        # Packing tells the LSTM the real length of each tweet, so the final
        # hidden state comes from the last REAL word, not from padding.
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (hidden, _) = self.encoder(packed)                # hidden: [1, B, H]
        return self.predictor(hidden.squeeze(0))             # [B, 2]


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over `loader`. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total_loss = correct = seen = 0
    with torch.set_grad_enabled(training):
        for texts, lengths, labels in loader:
            texts, labels = texts.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            preds = model(texts, lengths)
            loss = loss_fn(preds, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (preds.argmax(1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None)
    parser.add_argument("--limit", type=int, default=None, help="use only N tweets")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    set_seed(0)
    device = get_device()
    train_loader, val_loader, test_loader, vocab = get_text_loaders(args.csv, batch_size=64,
                                                                    limit=args.limit)
    # Book: OurFirstLSTM(hidden=100, embedding=300, vocab_size=20002)
    model = OurFirstLSTM(100, 300, len(vocab), vocab.pad_index).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss()
    print(model)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        print(f"Epoch {epoch}: train loss {tr_loss:.3f} acc {tr_acc:.2%} | "
              f"val loss {va_loss:.3f} acc {va_acc:.2%}")
    print(f"Test accuracy: {run_epoch(model, test_loader, criterion, device)[1]:.2%}")

    # --- Classifying new tweets -------------------------------------------
    def classify_tweet(tweet):
        categories = {0: "Negative", 1: "Positive"}
        ids = torch.tensor([vocab.encode(tokenize(tweet))], device=device)
        model.eval()
        with torch.no_grad():
            probs = model(ids, torch.tensor([ids.size(1)])).softmax(1)[0]
        return categories[probs.argmax().item()], probs.max().item()

    print()
    for t in ["I love this song so much", "my phone is broken again ugh",
              "the weather is not good", "the concert was not boring"]:
        label, p = classify_tweet(t)
        print(f"  {t!r:35s} -> {label} ({p:.0%})")

    torch.save({"model": model.state_dict(), "itos": vocab.itos}, OUT / "tweet_lstm.pth")
    print("\nSaved model + vocab ->", OUT / "tweet_lstm.pth")
