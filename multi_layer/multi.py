import torch
import torchvision
from torch.utils import data
from torchvision import transforms
from d2l import torch as d2l
from matplotlib import pyplot as plt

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

num_outputs = 10
num_hidden = 256

W1 = torch.nn.Parameter(torch.randn(resized_w * resized_h, num_hidden, requires_grad=True) * 0.01)
b1 = torch.nn.Parameter(torch.zeros(num_hidden, requires_grad=True))
W2 = torch.nn.Parameter(torch.randn(num_hidden, num_outputs, requires_grad=True) * 0.01)
b2 = torch.nn.Parameter(torch.zeros(num_outputs, requires_grad=True))
# W = torch.normal(0, 0.01, size=(resized_w * resized_h, num_outputs), requires_grad=True)
# b = torch.zeros(num_outputs, requires_grad=True)

def relu(X):
    return torch.max(X, torch.zeros_like(X))

def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition

def net(X: torch.Tensor):
    X = X.reshape((-1, resized_w * resized_h))
    H = relu(X@W1 + b1)
    return softmax(H@W2 + b2)

def loss(y_hat, y):
    def cross_entropy(y_hat, y):
        return - torch.log(y_hat[range(len(y_hat)), y])
    return cross_entropy(y_hat, y)

# y = torch.tensor([0, 2])
# y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
# y_hat[[0, 1], y]
# print(loss(y_hat, y))

def sgd(params, lr):  #@save
    """Minibatch stochastic gradient descent."""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad
            param.grad.zero_()

epoch = 5

def predict(w = 10, h = 10):
    correct = 0
    plt.suptitle("Softmax Regression", fontsize=16)
    for i in range(w * h):
        X, y = test_iter.dataset[i]
        y_hat = net(X.reshape(1, resized_w * resized_h)).argmax(dim=1)
        plt.subplot(w, h, i + 1)
        plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}')
        plt.imshow(X.permute(1, 2, 0).numpy())
        plt.axis('off')
        if y_hat == y:
            plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}', color='blue')
            correct += 1

    print(f'accuracy: {correct / (w * h):.2%}')

with torch.no_grad():
    predict()

updater = torch.optim.SGD([W1, b1, W2, b2], lr=0.1)

# solution 1
for i in range(epoch):
    for X, y in tran_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        updater.zero_grad()
        l.mean().backward()
        updater.step()
    with torch.no_grad():
        train_l = loss(net(X), y)
        print(f'epoch {i + 1}, loss {float(train_l.mean()):f}')
        predict()


# solution 2
# for i in range(epoch):
#     for X, y in tran_iter:
#         y_hat = net(X)
#         l = loss(y_hat, y)
#         l.mean().backward()
#         sgd([W1, b1, W2, b2], 0.1)
#     with torch.no_grad():
#         train_l = loss(net(X), y)
#         print(f'epoch {i + 1}, loss {float(train_l.mean()):f}')



plt.show()

