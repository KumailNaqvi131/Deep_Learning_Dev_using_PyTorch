"""
Chapter 5 — Text Classification
Topic 3: Getting the data, defining fields, building a vocabulary, batching

Book sections: "Getting Our Data: Tweets!", "Defining Fields",
               "Building a Vocabulary"

Pipeline:   raw tweet  ->  tokens  ->  integer ids  ->  padded batch tensor

Run:
    python 03_tokenize_and_vocab.py
    python 03_tokenize_and_vocab.py --csv training.1600000.processed.noemoticon.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from text_data import Vocab, get_text_loaders, load_tweets, make_tweet_csv, tokenize

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default=None, help="Sentiment140 CSV (optional)")
args = parser.parse_args()

# --- 1. Look at the raw CSV with pandas (as the book does) --------------------
csv_path = args.csv or make_tweet_csv()
df = pd.read_csv(csv_path, header=None, encoding="latin-1", nrows=10000)
df.columns = ["label", "id", "date", "query", "user", "text"]
print("Raw Sentiment140-format data:")
print(df.head())
print("\nLabel counts (0 = negative, 4 = positive):\n", df["label"].value_counts())

# The book keeps only the text + label and maps 4 -> 1:
df = df.drop(columns=["id", "date", "query", "user"])
df["label"] = df["label"].map({0: 0, 4: 1})
print("\nCleaned:\n", df.head(3))

# --- 2. Tokenizing ----------------------------------------------------------
sample = "@friend I LOVE this song!!! http://t.co/abc123 :)"
print("\nTokenize:", repr(sample))
print("  ->", tokenize(sample))

# --- 3. Build a vocabulary (most common words, capped at max_size) -----------
rows = load_tweets(args.csv)
vocab = Vocab([tokenize(t) for t, _ in rows], max_size=20000)
print(f"\nVocabulary size: {len(vocab)} (includes <pad>=0 and <unk>=1)")
print("10 most frequent words:", vocab.freqs.most_common(10))
print("First 15 entries of itos (index -> string):", vocab.itos[:15])

encoded = vocab.encode(tokenize("i love this zzzunknownword"))
print("\n'i love this zzzunknownword' ->", encoded, "(unknown words -> 1)")
print("decoded back ->", vocab.decode(encoded))

# --- 4. Batches: pad the sequences so they stack into one tensor ------------
train_loader, val_loader, test_loader, vocab = get_text_loaders(args.csv, batch_size=4)
texts, lengths, labels = next(iter(train_loader))
print("\nOne padded batch [batch, max_len]:\n", texts)
print("lengths:", lengths.tolist(), " labels:", labels.tolist())
for row in texts:
    print("  ", " ".join(vocab.decode(row.tolist())))
print("\nThe book's BucketIterator grouped tweets of similar length to reduce padding.\n"
      "Here, 04_lstm_tweet_classifier.py uses packed sequences so the LSTM skips padding.")
