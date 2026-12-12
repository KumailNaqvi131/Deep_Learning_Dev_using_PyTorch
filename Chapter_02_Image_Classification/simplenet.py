"""
SimpleNet: the same network explained in 02_simple_network.py, placed in an
importable module.

Why a separate file? Python can't `import 02_simple_network` because module
names can't start with a digit. Saving a *whole* model with torch.save(model)
also needs its class to be importable by name when you load it again.
"""

import torch.nn as nn
import torch.nn.functional as F


class SimpleNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(12288, 84)   # 64*64*3 inputs
        self.fc2 = nn.Linear(84, 50)
        self.fc3 = nn.Linear(50, num_classes)

    def forward(self, x):
        x = x.view(-1, 12288)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)                # raw scores (logits)
