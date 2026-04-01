import math
import random
import numpy as np
import torch
from torch import nn
from d2l import torch as d2l
from torch.utils import data
from matplotlib import pyplot as plt

max_degree = 10
train_size = 100
test_size = 100

W = np.zeros(max_degree)
W[0:4] = np.array([6, 7.2, -1.3, 3])

X = np.random.normal(size=(train_size + test_size, 1), scale=2)
poly_X = np.power(X, np.arange(max_degree))
poly_X = poly_X / np.array([math.gamma(i + 1) for i in range(max_degree)])

# f(x) = 6 + 7.2x + 1.3x^2 + 3x^3 + noise
y_0 = np.dot(poly_X, W)
y = y_0 + np.random.normal(0, 6, size=y_0.shape)

W, X, poly_X, y = [torch.tensor(x, dtype=
    torch.float32) for x in [W, X, poly_X, y]]

def train(train_X, train_y, test_X, test_y, lr):
    loss = nn.MSELoss(reduction='none')
    input_shape = train_X.shape[-1]
    net = nn.Sequential(nn.Linear(input_shape, 1))
    for param in net.parameters():
        param.data.normal_()
    batch_size = 10
    train_data = torch.utils.data.TensorDataset(train_X, train_y.reshape(-1, 1))
    train_iter = data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_data = torch.utils.data.TensorDataset(test_X, test_y.reshape(-1, 1))
    sgd = torch.optim.SGD(
        [{"params": net[0].weight, 'weight_decay': 0.01},
         {"params": net[0].bias,}],
        lr=lr)
    for _ in range(500):
        net.train()
        for X, y in train_iter:
            y_hat = net(X)
            l = loss(y_hat, y)
            sgd.zero_grad()
            l.mean().backward()
            sgd.step()
        print('weight:', net[0].weight.data.numpy())
    
    return net

W_count = 8
net = train(poly_X[:train_size, :W_count], y[:train_size], poly_X[train_size:, :W_count], y[train_size:], lr=0.01)

def random_color():
    return f'#{random.randint(0, 0xFFFFFF):06x}'

def draw_scatter(X, y):
    x_array = X.numpy()
    y_array = y.numpy()
    color = random_color()
    plt.scatter(x_array, y_array, color=color)


def draw_function(X, W, label=None):
    x_array = X.numpy()
    color = random_color()
    x_array = sorted(x_array)
    poly_X = np.power(x_array, np.arange(max_degree))
    poly_X = poly_X / np.array([math.gamma(i + 1) for i in range(max_degree)])
    
    y = np.dot(poly_X[:, :W.shape[-1]], W.numpy())

    # draw line with label
    plt.plot(x_array, y, color=color, label=label)

draw_scatter(X[train_size:, :], y[train_size:])
draw_scatter(X[:train_size, :], y[:train_size])
draw_function(X, net[0].weight.data.reshape(W_count), label='fitted')
draw_function(X, W, label='true')

plt.legend()
plt.show()
