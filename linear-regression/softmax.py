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

W = torch.nn.Parameter(torch.randn(resized_w * resized_h, num_outputs, requires_grad=True) * 0.01)
b = torch.nn.Parameter(torch.zeros(num_outputs, requires_grad=True))
# W = torch.normal(0, 0.01, size=(resized_w * resized_h, num_outputs), requires_grad=True)
# b = torch.zeros(num_outputs, requires_grad=True)

def softmax(X):
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition

def net(X: torch.Tensor):
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)

def loss(y_hat, y):
    def cross_entropy(y_hat, y):
        return - torch.log(y_hat[range(len(y_hat)), y])
    return cross_entropy(y_hat, y)

# y = torch.tensor([0, 2])
# y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
# y_hat[[0, 1], y]
# print(loss(y_hat, y))

def sgd(params, lr, batch_size):  #@save
    """Minibatch stochastic gradient descent."""
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()

epoch = 10

for i in range(epoch):
    for X, y in tran_iter:
        y_hat = net(X)
        l = loss(y_hat, y)
        l.sum().backward()
        sgd([W, b], 0.07, batch_size)
    with torch.no_grad():
        train_l = loss(net(X), y)
        print(f'epoch {i + 1}, loss {float(train_l.mean()):f}')

total = 100
correct = 0
plt.suptitle("Softmax Regression", fontsize=16)
for i in range(total):
    X, y = test_iter.dataset[i]
    y_hat = net(X.reshape(1, resized_w * resized_h)).argmax(dim=1)
    plt.subplot(10, 10, i + 1)
    plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}')
    plt.imshow(X.permute(1, 2, 0).numpy())
    plt.axis('off')
    if y_hat == y:
        plt.title(f'{test_iter.dataset.classes[y]} => {test_iter.dataset.classes[y_hat]}', color='blue')
        correct += 1

print(f'accuracy: {correct / total:.2%}')

plt.show()

