"""Partition des datasets entre nœuds : IID et non-IID (Dirichlet)."""
from __future__ import annotations

from typing import List

import numpy as np


def dirichlet_split(
    labels: np.ndarray,
    n_nodes: int,
    alpha: float,
    seed: int,
) -> List[List[int]]:
    """
    Partition non-IID par distribution de Dirichlet.
    Plus alpha est petit, plus la partition est hétérogène.
    """
    rng = np.random.default_rng(seed)
    parts: List[List[int]] = [[] for _ in range(n_nodes)]
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(alpha * np.ones(n_nodes))
        cuts = (np.cumsum(props) * len(idx)).astype(int)
        for node, spl in enumerate(np.split(idx, cuts[:-1])):
            parts[node].extend(spl.tolist())
    return parts


def iid_split(n_samples: int, n_nodes: int, seed: int) -> List[List[int]]:
    """Partition IID uniforme."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_samples)
    return [s.tolist() for s in np.array_split(idx, n_nodes)]
