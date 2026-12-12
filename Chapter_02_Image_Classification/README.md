# Chapter 2: Image Classification with PyTorch

This chapter builds a cat-vs-fish classifier with a plain fully connected network and walks through the full workflow: data, model, loss, optimizer, training loop, GPU, prediction and saving.

> **Data:** the book downloads cat and fish photos from ImageNet, and those links are mostly dead. Here, `common/image_data.py` draws cartoon cats and fish into `data/cats_fish/{train,val,test}/{cat,fish}/` the first time a script runs, using the same layout. To train on real photos, arrange them the same way and pass `--data /your/folder`.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | `Dataset`, transforms, `ImageFolder`, `DataLoader`, train/val/test splits | PyTorch and Data Loaders | `01_datasets_and_dataloaders.py` |
| 2 | Activation functions, building `SimpleNet` with `nn.Module` | Activation Functions, Creating a Network | `02_simple_network.py` |
| 3 | Loss functions (MSE, cross-entropy), optimizers (SGD, momentum, Adam), learning rate | Loss Functions, Optimizing | `03_loss_and_optimizer.py` |
| 4 | The full training and validation loop on the GPU | Training, Making It Work on the GPU | `04_training_loop.py` |
| 5 | Predicting single images, `state_dict` save and load | Making Predictions, Model Saving | `05_predict_and_save_load.py` |
| | `SimpleNet` in an importable module, used by scripts 04 and 05 | | `simplenet.py` |

## Run

```bash
cd Chapter_02_Image_Classification
python 01_datasets_and_dataloaders.py
python 02_simple_network.py
python 03_loss_and_optimizer.py
python 04_training_loop.py --epochs 10
python 05_predict_and_save_load.py
```

Outputs such as images, plots and `.pth` weights are written to `outputs/`.

## Corrections to the book's printed code
- `SimpleNet.forward` in the book applies `softmax` and then feeds the result into `CrossEntropyLoss`, which applies softmax again. The version here returns raw logits.
- `super(Net, self)` should be `super(SimpleNet, self)`, and `forward(self)` is missing its `x` argument.
