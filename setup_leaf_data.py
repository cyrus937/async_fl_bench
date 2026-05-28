#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(__file__)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from afl.data.leaf_setup import ensure_leaf_dataset  # type: ignore[reportMissingImports]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prépare automatiquement les datasets LEAF.")
    parser.add_argument("dataset", choices=["femnist", "celeba"])
    parser.add_argument("--root", default="./data", help="Racine des données du projet")
    parser.add_argument("--leaf-repo-root", default=None, help="Dossier cible du repo LEAF cloné")
    parser.add_argument("--non-iid", dest="non_iid", action="store_true", default=True)
    parser.add_argument("--iid", dest="non_iid", action="store_false")
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--train-mode", choices=["sample", "user"], default="sample")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--iid-user-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = {
        "simulation": {"seed": args.seed},
        "data": {
            "root": args.root,
            "backend": "leaf",
            "non_iid": args.non_iid,
            "leaf_auto_setup": True,
            "leaf_sample_fraction": args.sample_fraction,
            "leaf_train_mode": args.train_mode,
            "leaf_train_fraction": args.train_fraction,
            "leaf_iid_user_fraction": args.iid_user_fraction,
            "leaf_sample_seed": args.seed,
            "leaf_split_seed": args.seed + 1,
        },
    }
    if args.leaf_repo_root is not None:
        cfg["data"]["leaf_repo_root"] = args.leaf_repo_root
    if args.min_samples is not None:
        cfg["data"]["leaf_min_samples"] = args.min_samples

    data_dir = ensure_leaf_dataset(cfg, args.dataset)
    print(data_dir)


if __name__ == "__main__":
    main()
