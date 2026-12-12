"""
Chapter 9 — PyTorch in the Wild
Topic 6: Adversarial samples (fooling a model) and a simple defence

Book sections: "Adversarial Samples", "Black-Box Attacks",
               "Defending Against Adversarial Attacks"

Fast Gradient Sign Method (FGSM):
    x_adv = x + epsilon * sign( d loss / d x )
Take one small step in the direction that INCREASES the loss the most. The
change is tiny for a human but can flip the model's prediction.

Run:
    python 06_adversarial_samples.py
    -> outputs/adversarial.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms

from common import CLASSES, get_device, get_image_loaders, outputs_dir, set_seed

OUT = outputs_dir(__file__)
set_seed(0)
device = get_device()


class ModelToBreak(nn.Module):
    """The book's small CIFAR-10 style network (32x32 input), here for cats/fish."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# Pixel values kept in [0, 1] (no Normalize) so epsilon is in "pixel units"
tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
train_loader, _, test_loader = get_image_loaders(train_transforms=tf, eval_transforms=tf)


def fit(model, epochs=15, adversarial_eps=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if adversarial_eps:                     # defence: train on attacked images too
                x = torch.cat([x, fgsm(model, x, y, adversarial_eps)])
                y = torch.cat([y, y])
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return model.eval()


def fgsm(model, x, labels, epsilon):
    """Corrected version of the book's fgsm(): returns the adversarial images."""
    x = x.clone().detach().requires_grad_(True)     # we need gradients w.r.t. the INPUT
    loss = F.cross_entropy(model(x), labels)
    grad, = torch.autograd.grad(loss, x)
    return (x + epsilon * grad.sign()).clamp(0, 1).detach()


def accuracy_under_attack(model, epsilon):
    correct = total = 0
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        x_adv = fgsm(model, x, y, epsilon) if epsilon > 0 else x
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


print("Training ModelToBreak ...")
model = fit(ModelToBreak().to(device))
epsilons = [0.0, 0.01, 0.02, 0.05, 0.1]
print("\nTest accuracy under FGSM attack:")
for eps in epsilons:
    print(f"  epsilon {eps:.2f}: {accuracy_under_attack(model, eps):.2%}")

# Show originals, the (amplified) perturbation, and the adversarial images
x, y = next(iter(test_loader))
x, y = x[:8].to(device), y[:8].to(device)
x_adv = fgsm(model, x, y, 0.05)
with torch.no_grad():
    before, after = model(x).argmax(1), model(x_adv).argmax(1)
perturbation = (x_adv - x) * 5 + 0.5
torchvision.utils.save_image(torch.cat([x, perturbation, x_adv]), OUT / "adversarial.png", nrow=8)
print("\nPredictions before:", [CLASSES[i] for i in before.tolist()])
print("Predictions after :", [CLASSES[i] for i in after.tolist()])
print("Rows: original | perturbation (x5) | adversarial ->", OUT / "adversarial.png")

# --- Defence: adversarial training ----------------------------------------
print("\nAdversarial training (train on clean + FGSM images) ...")
robust = fit(ModelToBreak().to(device), adversarial_eps=0.05)
for eps in epsilons:
    print(f"  robust model, epsilon {eps:.2f}: {accuracy_under_attack(robust, eps):.2%}")

print("""
Black-box attacks: without access to the model's gradients, an attacker can
train their own SUBSTITUTE model on the target's answers and attack that.
Adversarial examples often TRANSFER between models.""")
