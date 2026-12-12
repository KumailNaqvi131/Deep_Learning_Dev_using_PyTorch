"""
Chapter 5 — Text Classification
Topic 5: Data augmentation for text

Book sections: "Data Augmentation", "Random Insertion", "Random Deletion",
               "Random Swap", "Back Translation", "Augmentation and torchtext"

These are the "EDA" (Easy Data Augmentation) techniques. Images can be
flipped and cropped. Text needs operations that keep its meaning roughly
the same.

Run:
    python 05_text_augmentation.py
"""

import random

random.seed(1)

# The book uses NLTK's WordNet for synonyms. A small built-in dictionary keeps
# this script dependency-free (pip install nltk to use WordNet instead).
SYNONYMS = {
    "love": ["adore", "like", "enjoy"], "great": ["excellent", "superb", "fine"],
    "movie": ["film", "picture"], "happy": ["glad", "cheerful", "joyful"],
    "bad": ["poor", "awful"], "day": ["afternoon", "morning"], "really": ["truly", "very"],
}


def get_synonyms(word):
    return SYNONYMS.get(word.lower(), [])


# --- 1. Synonym replacement --------------------------------------------
def synonym_replacement(words, n=1):
    words = words.copy()
    candidates = [i for i, w in enumerate(words) if get_synonyms(w)]
    for i in random.sample(candidates, min(n, len(candidates))):
        words[i] = random.choice(get_synonyms(words[i]))
    return words


# --- 2. Random insertion: add a synonym of a random word at a random spot -
def random_insertion(words, n=1):
    words = words.copy()
    for _ in range(n):
        candidates = [w for w in words if get_synonyms(w)]
        if not candidates:
            break
        synonym = random.choice(get_synonyms(random.choice(candidates)))
        words.insert(random.randint(0, len(words)), synonym)
    return words


# --- 3. Random deletion: drop each word with probability p ---------------
def random_deletion(words, p=0.5):
    if len(words) == 1:            # never return an empty sentence
        return words
    remaining = [w for w in words if random.uniform(0, 1) > p]
    return remaining or [random.choice(words)]


# --- 4. Random swap: swap two words, n times -------------------------------
def random_swap(words, n=5):
    words = words.copy()
    length = len(words)
    for _ in range(n):
        i, j = random.sample(range(length), 2)
        words[i], words[j] = words[j], words[i]
    return words


sentence = "I really love this great movie it made my day happy".split()
print("Original          :", " ".join(sentence))
print("Synonym replace   :", " ".join(synonym_replacement(sentence, n=2)))
print("Random insertion  :", " ".join(random_insertion(sentence, n=2)))
print("Random deletion   :", " ".join(random_deletion(sentence, p=0.2)))
print("Random swap       :", " ".join(random_swap(sentence, n=2)))


# --- 5. Using augmentation in a dataset (the "Augmentation and torchtext" idea)
def augment(text, p=0.5):
    """Apply one random EDA operation with probability p. Call it on TRAINING
    data only (e.g. inside a Dataset's __getitem__)."""
    if random.random() > p:
        return text
    op = random.choice([synonym_replacement, random_insertion, random_deletion, random_swap])
    kwargs = {"p": 0.1} if op is random_deletion else {"n": 1}
    return " ".join(op(text.split(), **kwargs))


print("\n5 augmented copies of one training tweet:")
for _ in range(5):
    print("  ", augment("i love this great movie", p=1.0))

# --- 6. Back translation -------------------------------------------------
print("""
Back translation (not run here): translate the sentence to another language and
back again, e.g. English -> French -> English, to get a natural paraphrase.
The book uses the Google Translate API. A free, offline alternative:
    pip install transformers sentencepiece
    from transformers import pipeline
    en_fr = pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
    fr_en = pipeline("translation", model="Helsinki-NLP/opus-mt-fr-en")
    fr_en(en_fr("I love this movie")[0]["translation_text"])
""")
