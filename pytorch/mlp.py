import torch
import torch.nn as nn


class NiceMLP(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_shape, 1, bias=False))

    def forward(self, X):
        return self.net(X)