"""
Text data helpers for Chapter 5 (replacing the retired torchtext API).

The book uses the Sentiment140 dataset (1.6 million tweets) via torchtext's
`Field`, `TabularDataset` and `BucketIterator`. torchtext is no longer
maintained, so here is the same pipeline in plain PyTorch:

    CSV -> clean & tokenize -> Vocab (word -> index) -> padded batches

Data:
  * By default we generate a small synthetic tweet file in the SAME format as
    Sentiment140 (columns: label, id, date, query, user, text; label 0 = negative,
    4 = positive), so it runs offline in seconds.
  * To use the real dataset, download `training.1600000.processed.noemoticon.csv`
    (Sentiment140 from Kaggle) and pass  --csv path/to/file.csv
"""

import csv
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from common.utils import DATA_ROOT

PAD, UNK = "<pad>", "<unk>"

# ---------------------------------------------------------------------------
# 1. Synthetic Sentiment140-style tweets
# ---------------------------------------------------------------------------
POSITIVE = ["love", "great", "awesome", "happy", "amazing", "fantastic", "good", "best",
            "excited", "wonderful", "fun", "beautiful", "perfect", "glad", "enjoyed"]
NEGATIVE = ["hate", "terrible", "awful", "sad", "horrible", "worst", "bad", "angry",
            "boring", "annoying", "tired", "sick", "disappointed", "broken", "miss"]
SUBJECTS = ["this movie", "my day", "the weather", "work", "this song", "the game",
            "my phone", "the new update", "lunch", "the concert", "school", "traffic",
            "this book", "the weekend", "my coffee"]
FILLERS = ["lol", "omg", "today", "right now", "again", "so much", "honestly", "ugh",
           "haha", "seriously", "tbh", "", "", ""]
TEMPLATES = [
    "{s} is {w}", "i {w} {s}", "{s} was so {w} {f}", "feeling {w} about {s} {f}",
    "{f} {s} {w}", "just {w} {s} {f}", "{s} {w} {w2}",
]


def _fake_tweet(rng, positive):
    words = POSITIVE if positive else NEGATIVE
    w, w2 = rng.choice(words), rng.choice(words)
    # negation flips the meaning ("not good" is negative) -> word order matters!
    if rng.random() < 0.15:
        w = "not " + rng.choice(NEGATIVE if positive else POSITIVE)
    text = rng.choice(TEMPLATES).format(s=rng.choice(SUBJECTS), w=w, w2=w2, f=rng.choice(FILLERS))
    if rng.random() < 0.3:
        text = f"@user{rng.randint(1, 999)} " + text
    if rng.random() < 0.2:
        text += " http://t.co/" + "".join(rng.choices("abcdefghij0123456789", k=6))
    if rng.random() < 0.3:
        text += rng.choice(["!", "!!", " :)", " :(", "..."])
    return text


def make_tweet_csv(path: Path = DATA_ROOT / "tweets" / "tweets_synthetic.csv",
                   n: int = 6000, seed: int = 0) -> Path:
    """Write a Sentiment140-format CSV (no header, latin-1) once."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="latin-1") as f:
        writer = csv.writer(f)
        for i in range(n):
            positive = rng.random() < 0.5
            writer.writerow([4 if positive else 0, 1000000 + i, "Mon Apr 06 22:19:45 PDT 2009",
                             "NO_QUERY", f"user{i}", _fake_tweet(rng, positive)])
    print(f"[data] wrote {n} synthetic tweets -> {path}")
    return path


def load_tweets(csv_path=None, limit=None):
    """Return a list of (text, label) with label 0 = negative, 1 = positive."""
    csv_path = Path(csv_path) if csv_path else make_tweet_csv()
    rows = []
    with open(csv_path, encoding="latin-1") as f:
        for row in csv.reader(f):
            label, text = int(row[0]), row[5]
            rows.append((text, 1 if label == 4 else 0))
    random.Random(0).shuffle(rows)
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------------------
# 2. Tokenizing
# ---------------------------------------------------------------------------
def tokenize(text: str):
    """Lower-case, replace @mentions/URLs with tokens, split into words.
    (The book uses spaCy via torchtext. This simple regex is enough for tweets.)"""
    text = text.lower()
    text = re.sub(r"https?://\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    text = re.sub(r"([!?.,:;()])", r" \1 ", text)   # split punctuation & emoticons
    return text.split()


# ---------------------------------------------------------------------------
# 3. Vocabulary: word <-> integer index
# ---------------------------------------------------------------------------
class Vocab:
    def __init__(self, token_lists, max_size=20000, min_freq=1):
        counts = Counter(tok for toks in token_lists for tok in toks)
        most_common = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = [PAD, UNK] + most_common             # index -> string
        self.stoi = {w: i for i, w in enumerate(self.itos)}  # string -> index
        self.freqs = counts

    def __len__(self):
        return len(self.itos)

    @property
    def pad_index(self):
        return self.stoi[PAD]

    def encode(self, tokens):
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, indices):
        return [self.itos[i] for i in indices]


# ---------------------------------------------------------------------------
# 4. Dataset + collate function (padding)
# ---------------------------------------------------------------------------
class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, rows, vocab):
        self.items = [(torch.tensor(vocab.encode(tokenize(t)) or [vocab.stoi[UNK]]), y)
                      for t, y in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_index):
    def collate(batch):
        seqs, labels = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs])
        padded = pad_sequence(seqs, batch_first=True, padding_value=pad_index)  # [B, max_len]
        return padded, lengths, torch.tensor(labels)
    return collate


def get_text_loaders(csv_path=None, batch_size=64, max_vocab=20000, limit=None):
    """Split 80/10/10, build the vocab on the TRAIN split only, return loaders + vocab."""
    rows = load_tweets(csv_path, limit)
    n = len(rows)
    train_rows, val_rows, test_rows = rows[:int(.8 * n)], rows[int(.8 * n):int(.9 * n)], rows[int(.9 * n):]
    vocab = Vocab([tokenize(t) for t, _ in train_rows], max_size=max_vocab)
    collate = make_collate(vocab.pad_index)
    mk = lambda r, sh: torch.utils.data.DataLoader(TweetDataset(r, vocab), batch_size=batch_size,
                                                   shuffle=sh, collate_fn=collate)
    return mk(train_rows, True), mk(val_rows, False), mk(test_rows, False), vocab
