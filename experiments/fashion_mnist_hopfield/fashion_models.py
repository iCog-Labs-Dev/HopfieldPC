"""Shared Fashion-MNIST model initialization for PC and backprop."""

import torch
from torch import nn


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.activation = nn.LeakyReLU(negative_slope=0.01)
        self.pool = nn.MaxPool2d(2)
        self.classifier = nn.Linear(128 * 7 * 7, 10)

    def forward(self, images):
        x = self.pool(self.activation(self.conv1(images)))
        x = self.pool(self.activation(self.conv2(x)))
        x = self.activation(self.conv3(x))
        return self.classifier(x.flatten(1))


class FashionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, images):
        hidden1 = torch.sigmoid(self.fc1(images.flatten(1)))
        hidden2 = torch.sigmoid(self.fc2(hidden1))
        return self.fc3(hidden2)


def initialized_model(model_class, seed):
    """Build the same CPU model for each learning rule without changing the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return model_class()
