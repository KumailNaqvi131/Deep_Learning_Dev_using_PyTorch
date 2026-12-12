# Chapter 9: PyTorch in the Wild

This chapter is a tour of more advanced techniques: mixup, label smoothing, super-resolution, GANs, object detection, adversarial attacks, attention and Transformers, GPT-2, and BERT-style fine-tuning.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | mixup: Beta-distributed blending of images and labels | Data Augmentation: Mixed and Smoothed | `01_mixup.py` |
| 2 | Label-smoothing loss, checked against PyTorch's built-in version | Label Smoothing | `02_label_smoothing.py` |
| 3 | Super-resolution network (PixelShuffle), PSNR compared with bicubic | Computer, Enhance! | `03_super_resolution.py` |
| 4 | DCGAN: generator vs discriminator, mode collapse | An Introduction to GANs, Training a GAN | `04_gan.py` |
| 5 | IoU, NMS, Faster R-CNN and Mask R-CNN from torchvision | Further Adventures in Image Detection | `05_object_detection.py` |
| 6 | FGSM attack, accuracy vs epsilon, adversarial training defence | Adversarial Samples | `06_adversarial_samples.py` |
| 7 | Scaled dot-product and multi-head attention, positional encoding, a Transformer classifier | The Transformer Architecture, Paying Attention | `07_attention_transformer.py` |
| 8 | GPT-2 generation by hand: greedy, temperature, top-k, top-p | GPT-2, Generating Text with GPT-2 | `08_gpt2_text_generation.py` |
| 9 | Fine-tuning BERT/DistilBERT on tweets; ULMFiT ideas | BERT, FastBERT, ULMFiT | `09_bert_text_classification.py` |

## Run

```bash
cd Chapter_09_PyTorch_in_the_Wild
python 01_mixup.py
python 02_label_smoothing.py
python 03_super_resolution.py
python 04_gan.py                           # add --steps 8000 for nicer samples
python 05_object_detection.py              # add --pretrained to download COCO weights (~160 MB)
python 06_adversarial_samples.py
python 07_attention_transformer.py
pip install transformers                   # for scripts 08 and 09
python 08_gpt2_text_generation.py          # downloads GPT-2 (~550 MB)
python 09_bert_text_classification.py --model google/bert_uncased_L-2_H-128_A-2
```

## Corrections to the book's printed code
- **mixup:** the book writes `(1-mixup * inputs_mix)` and `(1-beta * inputs_mix)`, which are operator-precedence bugs, and computes the loss on `output` rather than `output_mixed`. The version here also needs `reduction="none"` so each sample's loss can be weighted.
- **fgsm:** the book's function signature isn't valid Python (a default argument comes before non-default ones), and it reads `inputs.grad` from a tensor that never required gradients. The version here computes the gradient with respect to the input properly.
- Images and checkpoints are written to `outputs/`.
