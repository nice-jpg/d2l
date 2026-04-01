import hashlib
import os
import tarfile
import zipfile
import requests
import pandas as pd
import torch
import torch.nn as nn
from torch.utils import data

#@save
DATA_HUB = dict()
DATA_URL = 'http://d2l-data.s3-accelerate.amazonaws.com/'

def download(name, cache_dir=os.path.join('data', 'kaggle')):  #@save
    """下载一个DATA_HUB中的文件，返回本地文件名"""
    assert name in DATA_HUB, f"{name} 不存在于 {DATA_HUB}"
    url, sha1_hash = DATA_HUB[name]
    os.makedirs(cache_dir, exist_ok=True)
    fname = os.path.join(cache_dir, url.split('/')[-1])
    if os.path.exists(fname):
        sha1 = hashlib.sha1()
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:
            return fname  # 命中缓存
    print(f'正在从{url}下载{fname}...')
    r = requests.get(url, stream=True, verify=True)
    with open(fname, 'wb') as f:
        f.write(r.content)
    return fname

def download_extract(name, folder=None):  #@save
    """下载并解压zip/tar文件"""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, '只有zip/tar文件可以被解压缩'
    fp.extractall(base_dir)
    return os.path.join(base_dir, folder) if folder else data_dir

def download_all():  #@save
    """下载DATA_HUB中的所有文件"""
    for name in DATA_HUB:
        download(name)

DATA_HUB['kaggle_house_train'] = (  #@save
    DATA_URL + 'kaggle_house_pred_train.csv',
    '585e9cc93e70b39160e7921475f9bcd7d31219ce')

DATA_HUB['kaggle_house_test'] = (  #@save
    DATA_URL + 'kaggle_house_pred_test.csv',
    'fa19780a7b011d9b009e8bff8e99922a8ee2eb90')

train_data = pd.read_csv(download('kaggle_house_train'))
test_data = pd.read_csv(download('kaggle_house_test'))

def normalize(data):
    for col in data:
        if data[col].dtype == 'object':
            continue
        mean = data[col].mean()
        std = data[col].std()
        data[col] = (data[col] - mean) / std
        data[col].fillna(0, inplace=True)
    return pd.get_dummies(data, dummy_na=True, dtype=int)

normalized_data = normalize(pd.concat((train_data.iloc[:, 1: -1], test_data.iloc[:, 1:])))

train_size = train_data.shape[0]
train_features = torch.tensor(normalized_data[:train_size].values, dtype=torch.float32)
train_labels = torch.tensor(train_data.SalePrice.values, dtype=torch.float32).reshape(-1, 1)

def RMSE(y_hat, y):
    return torch.sqrt(torch.mean((torch.log(y_hat) - torch.log(y)) ** 2))

def train(train_features, train_labels, num_epochs, lr, weight_decay):
    loss = nn.MSELoss()
    input_shape = train_features.shape[-1]
    net = nn.Sequential(
        nn.Linear(input_shape, 128),
        nn.ReLU(),
        nn.Dropout(0.01),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.01),
        nn.Linear(64, 16),
        # nn.ReLU(),
        nn.Linear(16, 1)
    )
    train_data = torch.utils.data.TensorDataset(train_features, train_labels.reshape(-1, 1))
    train_iter = data.DataLoader(train_data, batch_size=10, shuffle=True)
    update = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(num_epochs):
        for X, y in train_iter:
            y_hat = net(X)
            l = loss(y_hat, y)
            update.zero_grad()
            l.backward()
            update.step()
        print('weight:', net[0].weight.data.numpy())
    return net

net = train(train_features, train_labels, num_epochs=100, lr=0.01, weight_decay=0.001)

with torch.no_grad():
    predict = net(train_features)
    print(f'训练RMSE: {RMSE(predict, train_labels):f}')

test_data['SalePrice'] = net(torch.tensor(normalized_data[train_size:].values, dtype=torch.float32)).detach().numpy()
test_data[['Id', 'SalePrice']].to_csv('submission.csv', index=False)