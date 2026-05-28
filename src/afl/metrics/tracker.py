"""Agrégation et sauvegarde des métriques de simulation."""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np


def aggregate_metrics(
    results: Dict[int, List[dict]],
    n_rounds: int,
) -> Dict[str, np.ndarray]:
    """
    Agrège les métriques de tous les nœuds par round.
    Retourne {'accuracy': array, 'loss': array} de taille n_rounds.
    """
    acc  = np.zeros(n_rounds)
    loss = np.zeros(n_rounds)
    cnt  = np.zeros(n_rounds)

    for node_metrics in results.values():
        for m in node_metrics:
            r = m["round"] - 1  # round est incrémenté après train
            if 0 <= r < n_rounds:
                acc[r]  += m["accuracy"]
                loss[r] += m["loss"]
                cnt[r]  += 1

    cnt = np.maximum(cnt, 1)
    return {"accuracy": acc / cnt, "loss": loss / cnt}


def save_metrics(
    results: Dict[int, List[dict]],
    cfg: dict,
    strategy: str,
    out_dir: str,
) -> None:
    """Sauvegarde les métriques brutes (par nœud) en JSON."""
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{cfg['data']['name']}_{strategy}"
    path = os.path.join(out_dir, f"{tag}_metrics.json")

    # Convertir en types sérialisables
    serializable = {
        str(node_id): metrics
        for node_id, metrics in results.items()
    }
    with open(path, "w") as f:
        json.dump({"config": cfg, "results": serializable}, f, indent=2)
    print(f"  Métriques sauvegardées → {path}")


def print_summary(
    agg: Dict[str, np.ndarray],
    strategy: str,
    n_rounds: int,
) -> None:
    """Affiche un résumé terminal."""
    acc  = agg["accuracy"]
    loss = agg["loss"]
    print(f"\n  {'─'*60}")
    print(f"  Stratégie : {strategy}")
    print(f"  Accuracy finale (round {n_rounds}) : {acc[-1]:.4f}")
    print(f"  Loss finale                         : {loss[-1]:.4f}")
    # Vitesse de convergence à 60%
    hits = np.where(acc >= 0.60)[0]
    if len(hits):
        print(f"  Premier round ≥ 60% acc            : round {hits[0]+1}")
    else:
        print(f"  Seuil 60% acc non atteint")
    print(f"  {'─'*60}")
