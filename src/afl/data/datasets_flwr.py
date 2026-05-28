"""
Chargement des datasets via `flwr_datasets`.

Datasets supportés :
  femnist : flwrlabs/femnist (partitionnement naturel/groupé par writer_id)
  celeba  : flwrlabs/celeba  (partitionnement naturel par celeb_id)
  cifar10 : cifar10          (IID ou Dirichlet selon cfg.data.non_iid)

API exposée :
  make_dataset(cfg) -> (node_datasets, (X_test, y_test))

Notes mémoire :
  - Les partitions train restent paresseuses (datasets HF + transforms à la volée).
  - Le test set est matérialisé en tenseurs (compatibilité avec le pipeline actuel).
  - `data.max_test_samples` permet de plafonner la taille du test set en RAM/VRAM.
"""
from __future__ import annotations

from math import ceil
from typing import Callable, Dict, List, Optional, Tuple
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from flwr_datasets import FederatedDataset
    from flwr_datasets.partitioner import (
        DirichletPartitioner,
        GroupedNaturalIdPartitioner,
        IidPartitioner,
        NaturalIdPartitioner,
    )
except ImportError as exc:  # pragma: no cover - dépend de l'env local
    raise ImportError(
        "Le backend Flower nécessite `flwr-datasets`. "
        "Installez les dépendances avec requirements.txt."
    ) from exc


_FDS_CACHE: Dict[Tuple, FederatedDataset] = {}


class _HFClassificationDataset(Dataset):
    def __init__(
        self,
        base,
        image_key: str,
        label_key: str,
        transform: Optional[Callable] = None,
    ):
        self.base = base
        self.image_key = image_key
        self.label_key = label_key
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        row = self.base[idx]
        x = row[self.image_key]
        y = row[self.label_key]
        if self.transform is not None:
            x = self.transform(x)
        return x, int(y)


def _get_or_create_fds(cache_key: Tuple, create_fn: Callable[[], FederatedDataset]):
    if cache_key not in _FDS_CACHE:
        _FDS_CACHE[cache_key] = create_fn()
    return _FDS_CACHE[cache_key]


def _test_to_tensors(
    test_ds: Dataset,
    batch_size: int,
    max_samples: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    count = 0

    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    for xb, yb in loader:
        if max_samples is None:
            xs.append(xb)
            ys.append(yb)
            continue

        remaining = max_samples - count
        if remaining <= 0:
            break

        take = min(remaining, xb.size(0))
        xs.append(xb[:take])
        ys.append(yb[:take])
        count += take
        if count >= max_samples:
            break

    if not xs:
        raise RuntimeError("Test dataset vide après chargement.")

    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _celeba_attr_name(cfg: dict) -> str:
    dc = cfg["data"]
    if "celeba_attr_name" in dc:
        return str(dc["celeba_attr_name"])

    idx = int(dc.get("celeba_attr", 20))
    celeba_attrs = [
        "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
        "Bald", "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
        "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
        "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
        "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
        "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline", "Rosy_Cheeks",
        "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Earrings",
        "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie",
        "Young",
    ]
    if idx < 0 or idx >= len(celeba_attrs):
        raise ValueError(f"Indice celeba_attr invalide: {idx}")
    return celeba_attrs[idx]


def _default_test_cap(dataset_name: str, cfg: dict) -> Optional[int]:
    dc = cfg["data"]
    if "max_test_samples" in dc:
        value = dc["max_test_samples"]
        return None if value in (None, 0) else int(value)
    if dataset_name in {"celeba", "femnist"}:
        return 5000
    return None


def _load_eval_split(fds: FederatedDataset, cfg: dict, dataset_name: str):
    dc = cfg["data"]
    try:
        return fds.load_split("test")
    except ValueError as exc:
        msg = str(exc)
        if "split" not in msg.lower() or "test" not in msg.lower():
            raise

        holdout_ratio = float(dc.get("eval_holdout_ratio", 0.2))
        if holdout_ratio <= 0.0 or holdout_ratio >= 1.0:
            raise ValueError(
                "data.eval_holdout_ratio doit être dans (0, 1) "
                "quand le split 'test' est absent."
            ) from exc

        seed = int(cfg["simulation"].get("seed", 42))
        train_split = fds.load_split("train")
        eval_split = train_split.train_test_split(
            test_size=holdout_ratio,
            seed=seed,
            shuffle=True,
        )["test"]
        warnings.warn(
            f"Le split 'test' est absent pour '{dataset_name}'. "
            f"Utilisation d'un holdout de {holdout_ratio:.0%} depuis 'train'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return eval_split


def _cifar10(cfg: dict):
    from torchvision import transforms

    dc = cfg["data"]
    n_nodes = cfg["simulation"]["n_nodes"]
    seed = cfg["simulation"]["seed"]
    non_iid = bool(dc.get("non_iid", False))
    alpha = float(dc.get("dirichlet_alpha", 0.5))

    if non_iid:
        partitioner = DirichletPartitioner(
            num_partitions=n_nodes,
            partition_by="label",
            alpha=alpha,
            seed=seed,
            shuffle=True,
        )
    else:
        partitioner = IidPartitioner(num_partitions=n_nodes)

    key = ("cifar10", n_nodes, non_iid, alpha, seed)
    fds = _get_or_create_fds(
        key,
        lambda: FederatedDataset(dataset="cifar10", partitioners={"train": partitioner}),
    )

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

    node_ds = [
        _HFClassificationDataset(
            fds.load_partition(partition_id=i, split="train"),
            image_key="img",
            label_key="label",
            transform=tf_tr,
        )
        for i in range(n_nodes)
    ]

    test_ds = _HFClassificationDataset(
        _load_eval_split(fds, cfg, "cifar10"),
        image_key="img",
        label_key="label",
        transform=tf_te,
    )
    Xte, yte = _test_to_tensors(
        test_ds,
        batch_size=int(dc.get("test_batch_size", 256)),
        max_samples=_default_test_cap("cifar10", cfg),
    )
    return node_ds, (Xte, yte)


def _femnist(cfg: dict):
    from torchvision import transforms

    dc = cfg["data"]
    n_nodes = cfg["simulation"]["n_nodes"]

    grouped_size = int(dc.get("femnist_group_size", ceil(3597 / max(1, n_nodes))))
    partitioner = GroupedNaturalIdPartitioner(
        partition_by="writer_id",
        group_size=max(1, grouped_size),
    )

    key = ("flwrlabs/femnist", n_nodes, grouped_size)
    fds = _get_or_create_fds(
        key,
        lambda: FederatedDataset(
            dataset="flwrlabs/femnist",
            partitioners={"train": partitioner},
        ),
    )

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1736,), (0.3317,)),
    ])

    node_ds = [
        _HFClassificationDataset(
            fds.load_partition(partition_id=i, split="train"),
            image_key="image",
            label_key="character",
            transform=tf,
        )
        for i in range(n_nodes)
    ]

    test_ds = _HFClassificationDataset(
        _load_eval_split(fds, cfg, "femnist"),
        image_key="image",
        label_key="character",
        transform=tf,
    )
    Xte, yte = _test_to_tensors(
        test_ds,
        batch_size=int(dc.get("test_batch_size", 256)),
        max_samples=_default_test_cap("femnist", cfg),
    )
    return node_ds, (Xte, yte)


def _celeba(cfg: dict):
    from torchvision import transforms

    dc = cfg["data"]
    n_nodes = cfg["simulation"]["n_nodes"]
    attr_name = _celeba_attr_name(cfg)

    partitioner = NaturalIdPartitioner(partition_by="celeb_id")
    key = ("flwrlabs/celeba", n_nodes, attr_name)
    fds = _get_or_create_fds(
        key,
        lambda: FederatedDataset(
            dataset="flwrlabs/celeba",
            partitioners={"train": partitioner},
        ),
    )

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

    node_ds = [
        _HFClassificationDataset(
            fds.load_partition(partition_id=i, split="train"),
            image_key="image",
            label_key=attr_name,
            transform=tf_tr,
        )
        for i in range(n_nodes)
    ]

    test_ds = _HFClassificationDataset(
        _load_eval_split(fds, cfg, "celeba"),
        image_key="image",
        label_key=attr_name,
        transform=tf_te,
    )
    Xte, yte = _test_to_tensors(
        test_ds,
        batch_size=int(dc.get("test_batch_size", 128)),
        max_samples=_default_test_cap("celeba", cfg),
    )
    return node_ds, (Xte, yte)


def make_dataset(cfg: dict) -> Tuple[List[Dataset], Tuple[torch.Tensor, torch.Tensor]]:
    """Retourne (node_datasets, (X_test, y_test)) via flwr_datasets."""
    name = cfg["data"]["name"].lower()
    loaders = {
        "femnist": _femnist,
        "celeba": _celeba,
        "cifar10": _cifar10,
    }
    if name not in loaders:
        raise ValueError(
            f"Dataset '{name}' non supporté avec backend flwr. "
            f"Supportés: {list(loaders)}"
        )
    return loaders[name](cfg)
