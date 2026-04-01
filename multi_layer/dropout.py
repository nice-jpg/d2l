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
y = y_0 + np.random.normal(0, 4, size=y_0.shape)

W, X, poly_X, y = [torch.tensor(x, dtype=
    torch.float32) for x in [W, X, poly_X, y]]

def train(train_X, train_y, lr):
    loss = nn.MSELoss()
    input_shape = train_X.shape[-1]
    net = nn.Sequential(
        nn.Linear(input_shape, 8),
        nn.ReLU(),
        # nn.Dropout(0.1),
        nn.Linear(8, 4),
        # nn.ReLU(),
        nn.Linear(4, 1)
    )
    train_data = torch.utils.data.TensorDataset(train_X, train_y.reshape(-1, 1))
    train_iter = data.DataLoader(train_data, batch_size=10, shuffle=True)
    update = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=0.0001)
    # torch.autograd.set_detect_anomaly(True)
    for _ in range(500):
        net.train()
        for Xi, y in train_iter:
            l = loss(net(Xi), y)
            update.zero_grad()
            l.backward()
            update.step()
        print('weight:', net[0].weight.data.numpy())
    return net

net = train(X[:train_size, :], y[:train_size], lr=0.01)

def random_color():
    return f'#{random.randint(0, 0xFFFFFF):06x}'

def draw_scatter(X, y, label=None):
    x_array = X.numpy()
    y_array = y.numpy()
    color = random_color()
    plt.scatter(x_array, y_array, color=color, label=label)

def draw_function(X, y, label=None):
    x_array = X.numpy()
    y_array = y.numpy() if isinstance(y, torch.Tensor) else y
    color = random_color()
    plt.plot(x_array, y_array, color=color, label=label)

draw_scatter(X[train_size:, :], y[train_size:], label='test')
draw_scatter(X[:train_size, :], y[:train_size], label='train')

def sort_by_X(X, y):
    sorted_indices = X[:, 0].argsort()
    return X[sorted_indices], y[sorted_indices]

sorted_X = sorted(X.numpy())
draw_function(*sort_by_X(X, y_0), label='true')
draw_function(*sort_by_X(X, net(X).detach()), label='fitted')

plt.legend()
plt.show()

# t = torch.tensor([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
# r = net(t)
# print(r)