import numpy as np
import torch
from torch.utils import data
from d2l import torch as d2l_torch

f, l = d2l_torch.synthetic_data(torch.tensor([6.7, 2.]), 1.3, 1000)
data.TensorDataset(f, l)
dataset = data.TensorDataset(f, l)
data_iter = data.DataLoader(dataset, batch_size=10, shuffle=True)