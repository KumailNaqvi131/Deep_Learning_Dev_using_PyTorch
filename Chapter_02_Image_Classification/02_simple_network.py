"""
Chapter 2 — Image Classification with PyTorch
Topic 2: Activation functions and building a network (SimpleNet)

Book sections: "Activation Functions", "Creating a Network"

Run:
    python 02_simple_network.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 1. Activation functions ---------------------------------------------------
# Without a non-linear "activation" between layers, stacking Linear layers
# collapses into ONE linear function. Activations let networks learn curves.
x = torch.linspace(-3, 3, 7)
print("x       :", x.tolist())
print("ReLU    :", [round(v, 2) for v in F.relu(x).tolist()], " <- max(0, x), the default choice")
print("Sigmoid :", [round(v, 2) for v in torch.sigmoid(x).tolist()], " <- squashes to (0, 1)")
print("Tanh    :", [round(v, 2) for v in torch.tanh(x).tolist()], " <- squashes to (-1, 1)")

# Softmax turns raw scores (logits) into probabilities that sum to 1.
logits = torch.tensor([2.0, 0.5])
probs = F.softmax(logits, dim=0)
print("\nlogits", logits.tolist(), "-> softmax", [round(p, 3) for p in probs.tolist()],
      "sum =", probs.sum().item())


# --- 2. SimpleNet: three fully connected (Linear) layers -----------------------
class SimpleNet(nn.Module):
    """A 64x64 RGB image -> 12288 numbers -> 84 -> 50 -> 2 class scores."""

    def __init__(self, num_classes=2):
        super().__init__()                   # always call the parent constructor
        self.fc1 = nn.Linear(12288, 84)      # 64 * 64 * 3 = 12288 inputs
        self.fc2 = nn.Linear(84, 50)
        self.fc3 = nn.Linear(50, num_classes)

    def forward(self, x):
        x = x.view(-1, 12288)                # flatten [B,3,64,64] -> [B,12288]
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        # NOTE: the book applies softmax here. We return raw scores (logits)
        # instead, because nn.CrossEntropyLoss applies softmax internally.
        # Applying it twice still trains, but more slowly.
        return x


if __name__ == "__main__":
    simplenet = SimpleNet()
    print("\n", simplenet, sep="")

    # Count parameters (weights + biases) layer by layer
    print("\nParameters per layer:")
    for name, p in simplenet.named_parameters():
        print(f"  {name:10s} {str(tuple(p.shape)):12s} -> {p.numel():,}")
    print(f"  total: {sum(p.numel() for p in simplenet.parameters()):,}")

    # Push a fake batch of 4 images through the network
    fake_batch = torch.rand(4, 3, 64, 64)
    out = simplenet(fake_batch)
    print("\nInput shape :", tuple(fake_batch.shape))
    print("Output shape:", tuple(out.shape), "-> 2 scores per image")
    print("Probabilities:\n", F.softmax(out, dim=1))
    print("Predicted classes:", out.argmax(dim=1).tolist(), "(untrained, so random!)")
