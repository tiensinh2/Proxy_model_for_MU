"""ResNet-18 CIFAR: conv đầu 3x3 stride 1 pad 1, bỏ maxpool, 4 stage [2,2,2,2], GAP, FC 10."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """width=64 là ResNet-18 chuẩn (vector đặc trưng 512 chiều). width khác chỉ dùng ở chế độ DEV."""

    def __init__(self, num_classes=10, width=64):
        super().__init__()
        w = width
        self.conv1 = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(w)
        cfg = [(w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)]
        layers, cin = [], w
        for cout, stride in cfg:
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.feat_dim = 8 * w
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x, return_features=False):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        feat = F.adaptive_avg_pool2d(out, 1).flatten(1)
        logits = self.fc(feat)
        return (logits, feat) if return_features else logits
