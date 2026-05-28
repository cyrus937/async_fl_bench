"""
Chargement et partitionnement des datasets.

Datasets supportés :
  synthetic  : make_classification sklearn
  mnist      : MNIST (28×28 gris, 10 classes)
  cifar10    : CIFAR-10 (32×32 RGB, 10 classes)
  cifar100   : CIFAR-100 (32×32 RGB, 100 classes)
  femnist    : EMNIST Letters comme proxy FEMNIST (28×28 gris, 26 classes)
  celeba     : CelebA (attrs binaires → tâche de classification)

Backends supportés :
    native : loaders torchvision/sklearn locaux
    flwr   : loaders `flwr_datasets`
    leaf   : loaders LEAF (TalwalkarLab/leaf) pour femnist/celeba

Notes CelebA :
  torchvision.datasets.CelebA nécessite un téléchargement manuel.
  Placez les fichiers dans data_cfg["root"]/celeba/.
  L'attribut cible est configurable via data_cfg.get("celeba_attr", 20)
  (20 = "Male" par défaut dans la liste CelebA).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, Subset, TensorDataset

from afl.data.partitioning import dirichlet_split, iid_split


# ── Entrée principale ─────────────────────────────────────────────────────────

def make_dataset(cfg: dict) -> Tuple[List[Dataset], Tuple[torch.Tensor, torch.Tensor]]:
    """
    Retourne (node_datasets, (X_test, y_test)).
    node_datasets[i] est le dataset local du nœud i.
    """
    dc = cfg["data"]
    backend = str(dc.get("backend", "native")).lower()
    if backend in {"flwr", "flower", "flwr_dataset", "flwr_datasets"}:
        from afl.data.datasets_flwr import make_dataset as _make_dataset_flwr
        return _make_dataset_flwr(cfg)
    if backend in {"leaf", "talwalkarlab", "leaf_repo"}:
        from afl.data.datasets_leaf import make_dataset as _make_dataset_leaf
        return _make_dataset_leaf(cfg)

    name = dc["name"].lower()

    loaders = {
        "synthetic": _synthetic,
        "mnist"    : _mnist,
        "cifar10"  : _cifar10,
        "cifar100" : _cifar100,
        "femnist"  : _femnist,
        "celeba"   : _celeba,
    }
    if name not in loaders:
        raise ValueError(f"Dataset inconnu : '{name}'. "
                         f"Disponibles : {list(loaders)}")
    return loaders[name](cfg)


# ── Helpers communs ───────────────────────────────────────────────────────────

def _partition(labels: np.ndarray, cfg: dict) -> List[List[int]]:
    dc = cfg["data"]
    n = cfg["simulation"]["n_nodes"]
    seed = cfg["simulation"]["seed"]
    if dc["non_iid"]:
        return dirichlet_split(labels, n, dc["dirichlet_alpha"], seed)
    return iid_split(len(labels), n, seed)


def _torchvision_split(
    train_ds: Dataset,
    test_ds: Dataset,
    cfg: dict,
) -> Tuple[List[Dataset], Tuple[torch.Tensor, torch.Tensor]]:
    """Utilitaire commun pour les datasets torchvision."""
    targets = np.array(
        train_ds.targets if hasattr(train_ds, "targets") else train_ds.labels
    )
    parts = _partition(targets, cfg)
    node_ds = [Subset(train_ds, p) for p in parts]

    # Test set → tenseurs globaux
    from torch.utils.data import DataLoader
    Xs, ys = [], []
    for xb, yb in DataLoader(test_ds, batch_size=512):
        Xs.append(xb); ys.append(yb)
    return node_ds, (torch.cat(Xs), torch.cat(ys))


# ── Synthetic ─────────────────────────────────────────────────────────────────

def _synthetic(cfg: dict):
    dc = cfg["data"]
    seed = cfg["simulation"]["seed"]
    n_samples = dc.get("n_samples", 20_000)
    n_features = dc.get("n_features", 20)
    n_classes = dc.get("n_classes", 4)

    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=int(n_features * 0.75),
        n_redundant=int(n_features * 0.1),
        n_classes=n_classes, n_clusters_per_class=1,
        random_state=seed,
    )
    X = StandardScaler().fit_transform(X)
    s = int(0.8 * len(X))
    Xtr = torch.tensor(X[:s], dtype=torch.float32)
    ytr = torch.tensor(y[:s], dtype=torch.long)
    Xte = torch.tensor(X[s:], dtype=torch.float32)
    yte = torch.tensor(y[s:], dtype=torch.long)

    parts = _partition(y[:s], cfg)
    node_ds = [TensorDataset(Xtr[p], ytr[p]) for p in parts]
    return node_ds, (Xte, yte)


# ── MNIST ─────────────────────────────────────────────────────────────────────

def _mnist(cfg: dict):
    from torchvision import datasets, transforms
    root = cfg["data"]["root"]
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    tr = datasets.MNIST(root, train=True,  download=True, transform=tf)
    te = datasets.MNIST(root, train=False, download=True, transform=tf)
    return _torchvision_split(tr, te, cfg)


# ── CIFAR-10 ──────────────────────────────────────────────────────────────────

def _cifar10(cfg: dict):
    from torchvision import datasets, transforms
    root = cfg["data"]["root"]
    tf_tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    tf_te = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    tr = datasets.CIFAR10(root, train=True,  download=True, transform=tf_tr)
    te = datasets.CIFAR10(root, train=False, download=True, transform=tf_te)
    return _torchvision_split(tr, te, cfg)


# ── CIFAR-100 ─────────────────────────────────────────────────────────────────

def _cifar100(cfg: dict):
    from torchvision import datasets, transforms
    root = cfg["data"]["root"]
    mean = (0.5071, 0.4867, 0.4408)
    std  = (0.2675, 0.2565, 0.2761)
    tf_tr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_te = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tr = datasets.CIFAR100(root, train=True,  download=True, transform=tf_tr)
    te = datasets.CIFAR100(root, train=False, download=True, transform=tf_te)
    return _torchvision_split(tr, te, cfg)


# ── FEMNIST (proxy via EMNIST Letters) ────────────────────────────────────────
from torchvision.datasets import MNIST, utils
from PIL import Image
import os
import shutil
class FEMNIST(MNIST):
    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super(MNIST, self).__init__(root, transform=transform, target_transform=target_transform)
        self.download = download
        self.download_link = 'https://media.githubusercontent.com/media/GwenLegate/femnist-dataset-PyTorch/main/femnist.tar.gz'
        self.file_md5 = 'a8a28afae0e007f1acb87e37919a21db'
        self.train = train
        self.root = root
        self.training_file = f'{self.root}/FEMNIST/processed/femnist_train.pt'
        self.test_file = f'{self.root}/FEMNIST/processed/femnist_test.pt'
        self.user_list = f'{self.root}/FEMNIST/processed/femnist_user_keys.pt'

        if not os.path.exists(f'{self.root}/FEMNIST/processed/femnist_test.pt') \
                or not os.path.exists(f'{self.root}/FEMNIST/processed/femnist_train.pt'):
            if self.download:
                self.dataset_download()
            else:
                raise RuntimeError('Dataset not found, set parameter download=True to download')

        if self.train:
            data_file = self.training_file
        else:
            data_file = self.test_file

        data_targets_users = torch.load(data_file)
        self.data, self.targets, self.users = torch.Tensor(data_targets_users[0]), torch.Tensor(data_targets_users[1]), data_targets_users[2]
        self.user_ids = torch.load(self.user_list)

    def __getitem__(self, index):
        img, target, user = self.data[index], int(self.targets[index]), self.users[index]
        img = Image.fromarray(img.numpy(), mode='F')
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target, user

    def dataset_download(self):
        paths = [f'{self.root}/FEMNIST/raw/', f'{self.root}/FEMNIST/processed/']
        for path in paths:
            if not os.path.exists(path):
                os.makedirs(path)

        # download files
        filename = self.download_link.split('/')[-1]
        utils.download_and_extract_archive(self.download_link, download_root=f'{self.root}/FEMNIST/raw/', filename=filename, md5=self.file_md5)

        files = ['femnist_train.pt', 'femnist_test.pt', 'femnist_user_keys.pt']
        for file in files:
            # move to processed dir
            shutil.move(os.path.join(f'{self.root}/FEMNIST/raw/', file), f'{self.root}/FEMNIST/processed/')

def _femnist(cfg: dict):
    """
    Utilise EMNIST 'letters' (28×28, 26 classes a–z) comme proxy FEMNIST.
    Pour le vrai FEMNIST du benchmark LEAF, télécharger depuis
    https://github.com/TalwalkarLab/leaf et passer le chemin dans data.root.
    """
    from torchvision import datasets, transforms
    root = cfg["data"]["root"]
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1736,), (0.3317,)),
    ])
    tr = FEMNIST(root='./data', train=True, transform=tf, target_transform=None, download=True)
    te = FEMNIST(root='./data', train=False, transform=tf, target_transform=None, download=True)
    # tr = datasets.EMNIST(root, split="letters", train=True,
    #                      download=True, transform=tf)
    # te = datasets.EMNIST(root, split="letters", train=False,
    #                      download=True, transform=tf)
    # EMNIST labels sont 1-indexed → remettre à 0-indexed
    tr.targets = tr.targets - 1
    te.targets = te.targets - 1
    return _torchvision_split(tr, te, cfg)


# ── CelebA ────────────────────────────────────────────────────────────────────

def _celeba(cfg: dict):
    """
    CelebA : classification binaire sur un attribut facial.
    Attribut par défaut : 20 (Male). Configurable via data.celeba_attr.

    Prérequis : télécharger CelebA depuis
    https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
    et placer les fichiers dans data.root/celeba/.
    """
    from torchvision import datasets, transforms
    root = cfg["data"]["root"]
    attr_idx = cfg["data"].get("celeba_attr", 20)

    tf_tr = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize(64),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    tf_te = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # Wrapper pour extraire un attribut unique comme label
    class CelebAAttr(Dataset):
        def __init__(self, base: Dataset, idx: int):
            self.base = base
            self.idx = idx
            # Construire targets pour la partition
            self.targets = torch.stack(
                [base[i][1] for i in range(len(base))]
            )[:, idx].tolist()

        def __len__(self): return len(self.base)

        def __getitem__(self, i):
            img, attrs = self.base[i]
            return img, int(attrs[self.idx])

    tr_base = datasets.CelebA(root, split="train", download=False, transform=tf_tr)
    te_base = datasets.CelebA(root, split="test",  download=False, transform=tf_te)

    tr = CelebAAttr(tr_base, attr_idx)
    te = CelebAAttr(te_base, attr_idx)

    targets_tr = np.array(tr.targets)
    parts = _partition(targets_tr, cfg)
    node_ds = [Subset(tr, p) for p in parts]

    from torch.utils.data import DataLoader
    Xs, ys = [], []
    for xb, yb in DataLoader(te, batch_size=256):
        Xs.append(xb); ys.append(yb)
    return node_ds, (torch.cat(Xs), torch.cat(ys))
