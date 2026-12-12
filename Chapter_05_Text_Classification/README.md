# Chapter 5: Text Classification

This chapter covers recurrent networks (RNN, LSTM, GRU), word embeddings, and a tweet sentiment classifier.

> **About torchtext:** the book uses torchtext's `Field`, `TabularDataset` and `BucketIterator`. That API was removed and torchtext is no longer maintained. `text_data.py` rebuilds the same pipeline in plain PyTorch (tokenizer, `Vocab`, `Dataset`, padding `collate_fn`), so you can see every step.
>
> **Data:** by default a synthetic Sentiment140-format CSV of 6,000 tweets is generated in `data/tweets/`. For the real 1.6 million tweets, download Sentiment140 (`training.1600000.processed.noemoticon.csv`) and pass `--csv <file>`.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | RNN unrolled by hand; RNN, LSTM and GRU shapes; bidirectional and stacked layers; vanishing gradients | Recurrent Neural Networks, LSTM, GRU, biLSTM | `01_rnn_lstm_gru_basics.py` |
| 2 | One-hot vs `nn.Embedding`, learning embeddings, pretrained vectors | Embeddings | `02_embeddings.py` |
| 3 | Loading the CSV with pandas, tokenizing, building a vocabulary, padded batches | Getting Our Data, Defining Fields, Building a Vocabulary | `03_tokenize_and_vocab.py` |
| 4 | `OurFirstLSTM` classifier with packed sequences, training, `classify_tweet()` | Creating Our Model, Updating the Training Loop, Classifying Tweets | `04_lstm_tweet_classifier.py` |
| 5 | Random insertion, deletion, swap, synonym replacement; back translation | Data Augmentation | `05_text_augmentation.py` |
| | Shared data pipeline: tokenizer, `Vocab`, `TweetDataset`, loaders | | `text_data.py` |

## Run

```bash
cd Chapter_05_Text_Classification
python 01_rnn_lstm_gru_basics.py
python 02_embeddings.py
python 03_tokenize_and_vocab.py
python 04_lstm_tweet_classifier.py --epochs 5
python 05_text_augmentation.py
```

## Key takeaways
- An LSTM's cell state and gates let it remember over long sequences, which a plain RNN struggles with.
- Embeddings are trainable lookup tables: word index in, dense vector out.
- Always build the vocabulary from the training split only.
- Pad sequences to batch them, and use `pack_padded_sequence` so the LSTM ignores the padding.
