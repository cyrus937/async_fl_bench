"""
Architectures de modèles.

  Dataset        → Modèle
  ─────────────────────────────
  synthetic      → MLP (BN)
  mnist          → CNN (BN)
  femnist        → CNN (BN)   même architecture que MNIST
  cifar10        → GN-LeNet   (GroupNorm, stable en petits batchs)
  cifar100       → ResNet-8   (GroupNorm)
  celeba         → MobileNet-lite (GroupNorm, 64×64 RGB)
"""

from __future__ import annotations
from math import floor

import torch
import torch.nn.functional as F
import torch.nn as nn


# ── MLP ───────────────────────────────────────────────────────────────────────


class MLP(nn.Module):
    def __init__(self, in_features: int, n_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── CNN MNIST / FEMNIST ───────────────────────────────────────────────────────


class CNN_28(nn.Module):
    """CNN pour images 28×28 niveaux de gris (MNIST, FEMNIST)."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            # nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            # nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            # nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

class CNN_FEMNIST(nn.Module):
    """CNN pour images 28×28 niveaux de gris (FEMNIST)."""

    def __init__(self, n_classes: int = 62):
        super().__init__()
        # 1.6 million params
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ── GN-LeNet CIFAR-10 ─────────────────────────────────────────────────────────

def classifier_input_calculator(y, z):
    """Given the input shape of GN_Lenet, returns the size of the output of the Sequential module.
    This function is helpful to compute the size of the input of the classifier.
    Args:
        - y : the size of the first dimension of a channel in an input data
        - z : the size of the second dimension of a channel in an input data
    Output:
        - The size of the output of the sequential module of the GN_Lenet

    Example:
        Given an image from MNIST, since the images have shape (1,24,24), the size of a single
        channel is (24,24). classifier_input_calculator(24,24) == 256 and 256 is indeed the
        required input for the classifier.
    """

    def down(x, y, z):
        """Computes the final shape of a 3D tensor of shape (x,y,z) after the Conv2d and
        Maxpool layers in the gn_lenet model.

        Args:
            x (Int): 1st dimension of the input tensor
            y (Int): 2nd dimension
            z (Int): 3rd dimension

        Returns:
            (Int, Int, Int): Shape of the output of the Conv2d + Maxpool Layer.
        """
        return x, floor((y - 3) / 2) + 1, floor((z - 3) / 2) + 1

    x, y, z = down(32, y, z)
    x, y, z = down(x, y, z)
    x, y, z = down(2 * x, y, z)

    return x * y * z

class GN_LeNet(nn.Module):
    """LeNet avec GroupNorm — stable sur petits batchs asynchrones."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(3, 32, 5, bias=False),
            nn.GroupNorm(1, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(32, 64, 5, bias=False),
            nn.GroupNorm(1, 64),
            nn.ReLU(),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1600, 256),
            nn.ReLU(),
            nn.Linear(256, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.01)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.b2(self.b1(x)).flatten(1))

class GNLeNet(nn.Module):
    """
    Inspired by original LeNet network for MNIST: https://ieeexplore.ieee.org/abstract/document/726791
    Layer parameters taken from: https://github.com/kevinhsieh/non_iid_dml/blob/master/apps/caffe/examples/cifar10/1parts/gnlenet_train_val.prototxt.template
    (with Group Normalisation).
    Results for previous model described in http://proceedings.mlr.press/v119/hsieh20a.html
    """

    def __init__(self, input_channel=3, output=10, model_input=(24, 24)):
        super(GNLeNet, self).__init__()

        self.input_channel = input_channel
        self.output = output
        self.model_input = model_input
        self.classifier_input = classifier_input_calculator(*model_input)

        self.features = nn.Sequential(
            nn.Conv2d(input_channel, 32, kernel_size=5, stride=1, padding=2),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.GroupNorm(2, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(2, 32),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(2, 64),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.classifier_input, output),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)

    def copy(self):
        c = GNLeNet(self.input_channel, self.output, self.model_input)
        for c1, s1 in zip(c.parameters(), self.parameters()):
            c1.mul_(0)
            c1.add_(s1)
        return c
# ── ResNet-8 CIFAR-100 ────────────────────────────────────────────────────────


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))


class ResNet8(nn.Module):
    """ResNet-8 avec GroupNorm pour CIFAR-100 en FL asynchrone."""

    def __init__(self, n_classes: int = 100):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
        )
        self.layer1 = ResBlock(64)
        self.pool1 = nn.MaxPool2d(2)
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
        )
        self.layer3 = ResBlock(128)
        self.pool2 = nn.MaxPool2d(2)
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.ReLU(),
        )
        self.pool3 = nn.AdaptiveAvgPool2d(2)
        self.classifier = nn.Linear(256 * 4, n_classes)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.layer1(x))
        x = self.layer2(x)
        x = self.pool2(self.layer3(x))
        x = self.layer4(x)
        x = self.pool3(x).flatten(1)
        return self.classifier(x)


# ── MobileNet-lite CelebA ─────────────────────────────────────────────────────


class MobileBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        g = min(in_c, 8)
        self.dw = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False),
            nn.GroupNorm(g, in_c),
            nn.ReLU(),
        )
        g2 = min(out_c, 8)
        self.pw = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, bias=False),
            nn.GroupNorm(g2, out_c),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.pw(self.dw(x))


class MobileLite(nn.Module):
    """MobileNet allégé pour CelebA 64×64 RGB, classification binaire."""

    def __init__(self, n_classes: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            MobileBlock(16, 32, 2),
            MobileBlock(32, 64, 2),
            MobileBlock(64, 128, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.classifier(self.pool(self.blocks(self.stem(x))).flatten(1))

class CNN_CELEBA(nn.Module):
    """CNN simple pour CelebA 64×64 RGB, classification binaire."""

    def __init__(self, n_classes: int = 2):
        super().__init__()
        # 2.8k parameters
        self.conv1 = nn.Conv2d(3, 32, 3, padding="same")
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 32, 3, padding="same")
        self.conv3 = nn.Conv2d(32, 32, 3, padding="same")
        self.conv4 = nn.Conv2d(32, 32, 3, padding="same")
        self.fc1 = nn.Linear(5 * 5 * 32, n_classes)

    def forward(self, x):
        x = F.relu(self.pool(self.conv1(x)))
        x = F.relu(self.pool(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = torch.flatten(x, 1)
        return self.fc1(x)


# ── Factory ───────────────────────────────────────────────────────────────────


def build_model(cfg: dict) -> nn.Module:
    """Construit le modèle adapté au dataset."""
    dc = cfg["data"]
    name = dc["name"].lower()
    backend = str(dc.get("backend", "native")).lower()

    if name == "synthetic":
        return MLP(
            dc.get("n_features", 20),
            dc.get("n_classes", 4),
            dc.get("hidden_size", 128),
        )
    if name in ("mnist", "femnist"):
        if name == "mnist":
            n_classes = int(dc.get("n_classes", 10))
        elif backend in {"flwr", "flower", "flwr_dataset", "flwr_datasets", "leaf", "talwalkarlab", "leaf_repo"}:
            n_classes = int(dc.get("n_classes", 62))
        else:
            n_classes = int(dc.get("n_classes", 26))
        return CNN_28(n_classes) if name == "mnist" else CNN_FEMNIST(n_classes)
    if name == "cifar10":
        # return GN_LeNet(10)
        return GNLeNet(3, 10, (32, 32))
    if name == "cifar100":
        return ResNet8(100)
    if name == "celeba":
        # return MobileLite(2)
        return CNN_CELEBA(2)

    raise ValueError(f"Pas de modèle défini pour le dataset '{name}'")
