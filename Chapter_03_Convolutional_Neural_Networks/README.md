# Chapter 3: Convolutional Neural Networks

This chapter replaces the fully connected SimpleNet with a convolutional network, then looks at the famous architectures (AlexNet, Inception, VGG, ResNet) and at BatchNorm.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Convolution by hand, `nn.Conv2d` (stride, padding), max/avg/adaptive pooling, dropout | Convolutions, Pooling, Dropout | `01_convolutions_pooling_dropout.py` |
| 2 | `CNNNet`, an AlexNet-style model trained on cats vs fish | Our First Convolutional Model | `02_cnnnet_training.py` |
| 3 | AlexNet, VGG, Inception, ResNet and others in torchvision: size, speed, structure, pretrained weights | History of CNN Architectures, Using Pretrained Models | `03_famous_architectures.py` |
| 4 | BatchNorm: what it does and a training comparison with and without it | BatchNorm | `04_batchnorm.py` |

## Run

```bash
cd Chapter_03_Convolutional_Neural_Networks
python 01_convolutions_pooling_dropout.py
python 02_cnnnet_training.py --epochs 10
python 03_famous_architectures.py              # add --pretrained to download ResNet-18 weights
python 04_batchnorm.py
```

## Key takeaways
- A convolution slides a small learned filter over the image. It uses far fewer parameters than a `Linear` layer and keeps spatial structure.
- Output size = `floor((n + 2*padding - kernel) / stride) + 1`.
- `AdaptiveAvgPool2d` fixes the output size, so a network can accept different input sizes.
- Dropout and BatchNorm behave differently in `train()` and `eval()` mode, so always switch modes.
- ResNet's skip connection (`out = F(x) + x`) is what makes very deep networks trainable.
