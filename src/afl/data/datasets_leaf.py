"""
Chargement des datasets LEAF (TalwalkarLab/leaf).

Backends supportés :
  - femnist : fichiers JSON LEAF (vecteurs 28x28 aplatis, 62 classes)
  - celeba  : fichiers JSON LEAF (noms d'images + label binaire Smiling)

Convention attendue (préprocessing LEAF, idéalement avec `-t sample`) :
  <leaf_root>/<dataset>/data/
    train/*.json
    test/*.json

Pour CelebA, les images doivent aussi être présentes dans :
  <leaf_root>/celeba/data/raw/img_align_celeba/

Politique de partitionnement :
    - non_iid=True  -> préprocessing LEAF en niid + partition naturelle par utilisateur
    - non_iid=False -> préprocessing LEAF en iid + regroupement des utilisateurs LEAF

Le test set retourné est global et partagé par tous les nœuds.
"""
from __future__ import annotations

import json
import os
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from afl.data.leaf_setup import ensure_leaf_dataset


class _LeafFemnistDataset(Dataset):
    def __init__(
        self,
        xs: Sequence[Sequence[float]],
        ys: Sequence[int],
        transform: Optional[Callable] = None,
    ):
        self.xs = xs
        self.ys = ys
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ys)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.xs[idx], dtype=torch.float32).view(1, 28, 28)
        y = int(self.ys[idx])
        if self.transform is not None:
            x = self.transform(x)
        return x, y


class _LeafCelebADataset(Dataset):
    def __init__(
        self,
        image_names: Sequence[str],
        ys: Sequence[int],
        image_dir: str,
        transform: Optional[Callable] = None,
    ):
        self.image_names = list(image_names)
        self.ys = list(ys)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ys)

    def __getitem__(self, idx: int):
        image_path = os.path.join(self.image_dir, self.image_names[idx])
        with Image.open(image_path) as img:
            x = img.convert("RGB")
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.ys[idx])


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


def _default_test_cap(dataset_name: str, cfg: dict) -> Optional[int]:
    dc = cfg["data"]
    if "max_test_samples" in dc:
        value = dc["max_test_samples"]
        return None if value in (None, 0) else int(value)
    if dataset_name in {"celeba", "femnist"}:
        return 5000
    return None


def _resolve_leaf_root(cfg: dict, dataset_name: str) -> str:
    dc = cfg["data"]
    candidates = []

    leaf_root = dc.get("leaf_root")
    if leaf_root:
        candidates.append(os.path.join(str(leaf_root), dataset_name, "data"))
        candidates.append(str(leaf_root))

    root = dc.get("root", "./data")
    candidates.extend([
        os.path.join(str(root), "leaf", dataset_name, "data"),
        os.path.join(str(root), dataset_name, "data"),
        os.path.join(str(root), dataset_name),
        str(root),
    ])

    for candidate in candidates:
        train_dir = os.path.join(candidate, "train")
        test_dir = os.path.join(candidate, "test")
        if os.path.isdir(train_dir) and os.path.isdir(test_dir):
            return candidate

    if bool(dc.get("leaf_auto_setup", True)):
        auto_data_dir = ensure_leaf_dataset(cfg, dataset_name)
        train_dir = os.path.join(auto_data_dir, "train")
        test_dir = os.path.join(auto_data_dir, "test")
        if os.path.isdir(train_dir) and os.path.isdir(test_dir):
            return auto_data_dir

    searched = "\n  - ".join(dict.fromkeys(os.path.abspath(p) for p in candidates))
    raise FileNotFoundError(
        f"Impossible de trouver les données LEAF pour '{dataset_name}'.\n"
        f"Répertoires testés :\n  - {searched}\n"
        "Attendu : un dossier contenant 'train/' et 'test/' générés par LEAF."
    )


def _load_leaf_split(split_dir: str) -> Tuple[List[str], Dict[str, dict]]:
    users: List[str] = []
    user_data: Dict[str, dict] = {}

    files = sorted(f for f in os.listdir(split_dir) if f.endswith(".json"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier JSON LEAF trouvé dans {split_dir}")

    for filename in files:
        with open(os.path.join(split_dir, filename), "r") as f:
            data = json.load(f)
        file_users = data.get("users", [])
        file_user_data = data.get("user_data", {})
        users.extend(file_users)
        for user in file_users:
            user_data[user] = file_user_data[user]

    return users, user_data


def _group_natural_datasets(
    datasets: List[Dataset],
    n_nodes: int,
) -> List[Dataset]:
    if not datasets:
        raise RuntimeError("Aucun dataset utilisateur LEAF chargé.")

    if n_nodes == len(datasets):
        return datasets

    if n_nodes < len(datasets):
        bins: List[List[Dataset]] = [[] for _ in range(n_nodes)]
        loads = [0] * n_nodes
        order = sorted(range(len(datasets)), key=lambda i: len(datasets[i]), reverse=True)
        for idx in order:
            target = min(range(n_nodes), key=lambda b: loads[b])
            bins[target].append(datasets[idx])
            loads[target] += len(datasets[idx])
        return [ds_list[0] if len(ds_list) == 1 else ConcatDataset(ds_list) for ds_list in bins]

    warnings.warn(
        "n_nodes > nombre d'utilisateurs LEAF dans la partition naturelle; "
        "les plus gros utilisateurs sont découpés pour atteindre n_nodes.",
        RuntimeWarning,
        stacklevel=2,
    )
    out = list(datasets)
    while len(out) < n_nodes:
        split_idx = max(range(len(out)), key=lambda i: len(out[i]))
        ds = out.pop(split_idx)
        if len(ds) < 2:
            out.insert(split_idx, ds)
            break
        mid = len(ds) // 2
        left = Subset(ds, list(range(0, mid)))
        right = Subset(ds, list(range(mid, len(ds))))
        out.extend([left, right])
    if len(out) != n_nodes:
        raise ValueError(
            f"Impossible de produire exactement {n_nodes} nœuds à partir de {len(datasets)} utilisateurs LEAF."
        )
    return out


def _build_global_test_dataset(user_datasets: List[Dataset]) -> Dataset:
    if not user_datasets:
        raise RuntimeError("Aucun utilisateur dans le split test LEAF.")
    return user_datasets[0] if len(user_datasets) == 1 else ConcatDataset(user_datasets)


def _femnist(cfg: dict):
    dc = cfg["data"]
    n_nodes = int(cfg["simulation"]["n_nodes"])
    non_iid = bool(dc.get("non_iid", True))

    leaf_data_dir = _resolve_leaf_root(cfg, "femnist")
    train_users, train_user_data = _load_leaf_split(os.path.join(leaf_data_dir, "train"))
    test_users, test_user_data = _load_leaf_split(os.path.join(leaf_data_dir, "test"))

    from torchvision import transforms

    tf = transforms.Normalize((0.1736,), (0.3317,))

    train_user_datasets = [
        _LeafFemnistDataset(
            train_user_data[user]["x"],
            train_user_data[user]["y"],
            transform=tf,
        )
        for user in train_users
        if train_user_data[user]["y"]
    ]
    test_user_datasets = [
        _LeafFemnistDataset(
            test_user_data[user]["x"],
            test_user_data[user]["y"],
            transform=tf,
        )
        for user in test_users
        if test_user_data[user]["y"]
    ]

    if non_iid:
        node_ds = _group_natural_datasets(train_user_datasets, n_nodes)
    else:
        node_ds = _group_natural_datasets(train_user_datasets, n_nodes)

    test_ds = _build_global_test_dataset(test_user_datasets)
    Xte, yte = _test_to_tensors(
        test_ds,
        batch_size=int(dc.get("test_batch_size", 256)),
        max_samples=_default_test_cap("femnist", cfg),
    )
    return node_ds, (Xte, yte)


def _resolve_celeba_image_dir(leaf_data_dir: str, cfg: dict) -> str:
    dc = cfg["data"]
    candidates = []

    if dc.get("celeba_image_dir"):
        candidates.append(str(dc["celeba_image_dir"]))

    candidates.extend([
        os.path.join(leaf_data_dir, "raw", "img_align_celeba"),
        os.path.join(os.path.dirname(leaf_data_dir), "raw", "img_align_celeba"),
    ])

    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate

    searched = "\n  - ".join(dict.fromkeys(os.path.abspath(p) for p in candidates))
    raise FileNotFoundError(
        "Impossible de trouver le dossier d'images CelebA LEAF.\n"
        f"Répertoires testés :\n  - {searched}"
    )


def _celeba(cfg: dict):
    dc = cfg["data"]
    n_nodes = int(cfg["simulation"]["n_nodes"])
    non_iid = bool(dc.get("non_iid", True))

    leaf_data_dir = _resolve_leaf_root(cfg, "celeba")
    image_dir = _resolve_celeba_image_dir(leaf_data_dir, cfg)
    train_users, train_user_data = _load_leaf_split(os.path.join(leaf_data_dir, "train"))
    test_users, test_user_data = _load_leaf_split(os.path.join(leaf_data_dir, "test"))

    from torchvision import transforms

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

    train_user_datasets = [
        _LeafCelebADataset(
            train_user_data[user]["x"],
            train_user_data[user]["y"],
            image_dir=image_dir,
            transform=tf_tr,
        )
        for user in train_users
        if train_user_data[user]["y"]
    ]
    test_user_datasets = [
        _LeafCelebADataset(
            test_user_data[user]["x"],
            test_user_data[user]["y"],
            image_dir=image_dir,
            transform=tf_te,
        )
        for user in test_users
        if test_user_data[user]["y"]
    ]

    if non_iid:
        node_ds = _group_natural_datasets(train_user_datasets, n_nodes)
    else:
        node_ds = _group_natural_datasets(train_user_datasets, n_nodes)

    test_ds = _build_global_test_dataset(test_user_datasets)
    Xte, yte = _test_to_tensors(
        test_ds,
        batch_size=int(dc.get("test_batch_size", 128)),
        max_samples=_default_test_cap("celeba", cfg),
    )
    return node_ds, (Xte, yte)


def make_dataset(cfg: dict) -> Tuple[List[Dataset], Tuple[torch.Tensor, torch.Tensor]]:
    name = cfg["data"]["name"].lower()
    loaders = {
        "femnist": _femnist,
        "celeba": _celeba,
    }
    if name not in loaders:
        raise ValueError(
            f"Dataset '{name}' non supporté avec backend leaf. Supportés: {list(loaders)}"
        )
    return loaders[name](cfg)
