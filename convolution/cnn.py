import pandas as pd
import torch
import torch.nn as nn

import torchvision
from torch.utils import data
from torchvision import transforms

import matplotlib.pyplot as plt
import d2l.torch as d2l_torch

resized_w = 32
resized_h = 32
batch_size = 64

trans = transforms.Compose([transforms.Resize((resized_w, resized_h)), transforms.ToTensor()])

minist_train = torchvision.datasets.FashionMNIST(root="data", train=True, download=True, transform=trans)
minist_test = torchvision.datasets.FashionMNIST(root="data", train=False, download=True, transform=trans)

tran_iter = data.DataLoader(minist_train, batch_size=batch_size, shuffle=True)
test_iter = data.DataLoader(minist_test, batch_size=batch_size, shuffle=False)

def show(img: torch.Tensor):
    plt.imshow(img.permute(1, 2, 0).numpy())
    plt.show()

epoch = 10
num_outputs = 10

net = nn.Sequential(
    # cnn
    nn.Conv2d(1, 6, kernel_size=(5, 5)),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=(2, 2), stride=2),
    nn.Conv2d(6, 16, kernel_size=(5, 5)),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=(2, 2), stride=2),

    # fully connected
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 128),
    nn.ReLU(),
    nn.Linear(128, 32),
    nn.ReLU(),
    nn.Linear(32, num_outputs)
)

loss = nn.CrossEntropyLoss()
update = torch.optim.SGD(net.parameters(), lr=0.01)

def predict(w = 10, h = 10):
    correct = 0
    plt.suptitle("CNN", fontsize=16)
    for i in range(w * h):
        X, y = tran_iter.dataset[i]
        y_hat = net(X.reshape(1, 1, resized_w, resized_h)).argmax(dim=1)
        plt.subplot(w, h, i + 1)
        plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}')
        plt.imshow(X.permute(1, 2, 0).numpy())
        plt.axis('off')
        if y_hat == y:
            plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}', color='blue')
            correct += 1

    print(f'accuracy: {correct / (w * h):.2%}')

# tran_iter = d2l_torch.load_data_fashion_mnist()

for i in range(epoch):
    net.train()
    for X, y in tran_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        update.zero_grad()
        l.mean().backward()
        update.step()
    with torch.no_grad():
        train_l = loss(net(X), y)
        print(f'epoch {i + 1}, loss {float(train_l.mean()):f}')
        predict()

plt.show()
