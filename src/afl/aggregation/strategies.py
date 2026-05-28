"""
Stratégies d'agrégation pour l'apprentissage fédéré décentralisé.

Signature commune de toutes les fonctions :
    agg_fn(pa, pb, round_a, round_b, size_a, size_b,
           degree_a, degree_b, round_agg_a, round_agg_b,
           **hyperparams) -> List[Tensor]

pa, pb          : paramètres des nœuds A et B (List[Tensor], sur device)
round_a, round_b: rounds locaux
size_a, size_b  : tailles dataset
degree_a, degree_b: tailles de vue gossip
round_agg_a/b   : compteur d'agrégations dans la phase (Progressive)
**hyperparams   : staleness_lambda, poly_beta, spga_beta, spga_floor, ...
"""
from __future__ import annotations

from typing import Callable, Dict, List

import torch


# ── Méthodes de référence ─────────────────────────────────────────────────────

def agg_simple(pa, pb, round_a, round_b, size_a=1, size_b=1, **k):
    """
    Moyenne pondérée par dataset (Simple Average / FedAvg-style).
    θ_new = (dA·θA + dB·θB) / (dA + dB)
    Réf : McMahan et al. (2017). FedAvg. AISTATS. arXiv:1602.05629
    """
    dA, dB = float(size_a), float(size_b)
    d = dA + dB
    return [(dA * a + dB * b) / d for a, b in zip(pa, pb)]


def agg_gossip(pa, pb, round_a, round_b, degree_a=3, size_a=1, size_b=1, **k):
    """
    Push-Pull Gossip pondéré par dataset.
    α = [dB/(dA+dB)] / (deg+1)  →  θ = θA + α·(θB−θA)

    ⚠ Le diviseur (deg+1) vient de D-PSGD (Lian 2017) adapté pour communications
      simultanées avec tous les voisins. Dans Hegedűs (one-to-one), il surestime
      le freinage. Voir SPGA pour la version corrigée.

    Réf : Lian et al. (2017). D-PSGD. NeurIPS. arXiv:1705.09056
           McMahan et al. (2017). FedAvg. AISTATS. arXiv:1602.05629
    """
    dA, dB = float(size_a), float(size_b)
    alpha = (dB / (dA + dB)) / (degree_a + 1)
    return [a + alpha * (b - a) for a, b in zip(pa, pb)]


def agg_fedavg(pa, pb, round_a, round_b, size_a=1, size_b=1, **k):
    """
    Async-FedAvg : décroissance polynomiale β=1 (linéaire).
    w(τ) = 1/(1+τ),  τ = max(rA - rB, 0)
    Réf : Xie, Koyejo, Gupta (2019). FedAsync §5.2. arXiv:1903.03934
    """
    dA, dB = float(size_a), float(size_b)
    tau = max(round_a - round_b, 0)
    w = 1.0 / (1.0 + tau)
    d = dA + dB * w
    return [(dA * a + dB * w * b) / d for a, b in zip(pa, pb)]


def agg_staleness_exp(pa, pb, round_a, round_b,
                      staleness_lambda=0.9, size_a=1, size_b=1, **k):
    """
    Staleness-Aware : décroissance exponentielle.
    w(τ) = λ^τ
    Inspiré par : SAFA (Wu 2020). Note : DC-ASGD (Zheng 2017) utilise
    une compensation Taylor, pas ce weighting direct.
    """
    dA, dB = float(size_a), float(size_b)
    tau = max(round_a - round_b, 0)
    w = staleness_lambda ** tau
    d = dA + dB * w
    return [(dA * a + dB * w * b) / d for a, b in zip(pa, pb)]


def agg_poly(pa, pb, round_a, round_b,
             poly_beta=0.5, size_a=1, size_b=1, **k):
    """
    Poly-Staleness : décroissance polynomiale β configurable.
    w(τ) = 1/(1+τ)^β  (β=0.5 → FedBuff style)
    Réf : Xie et al. (2019) §5.2 ; Nguyen et al. (2022) FedBuff AISTATS.
    """
    dA, dB = float(size_a), float(size_b)
    tau = max(round_a - round_b, 0)
    w = 1.0 / ((1.0 + tau) ** poly_beta)
    d = dA + dB * w
    return [(dA * a + dB * w * b) / d for a, b in zip(pa, pb)]


# ── Méthodes P2P littérature ──────────────────────────────────────────────────

def agg_adpsgd(pa, pb, round_a, round_b, degree_a=3, degree_b=3, **k):
    """
    AD-PSGD : poids Metropolis-Hastings.
    w = 1/(1+max(degA, degB))  →  θ = (1−w)·θA + w·θB
    Matrice de mélange doublement stochastique.
    Réf : Lian et al. (2018). AD-PSGD. ICML. arXiv:1710.06952
    """
    w = 1.0 / (1.0 + max(degree_a, degree_b))
    return [(1.0 - w) * a + w * b for a, b in zip(pa, pb)]


def agg_d2(pa, pb, round_a, round_b,
           degree_a=3, size_a=1, size_b=1, **k):
    """
    D² aggregation step (paramètres uniquement).
    Le correcteur de variance v est géré dans node.py (_aggregate_with).
    Réf : Tang et al. (2018). D². ICML. arXiv:1803.07068
    """
    dA, dB = float(size_a), float(size_b)
    alpha = (dB / (dA + dB)) / (degree_a + 1)
    return [a + alpha * (b - a) for a, b in zip(pa, pb)]


# ── Méthodes proposées ────────────────────────────────────────────────────────

def agg_progressive(pa, pb, round_a, round_b,
                    size_a=1, size_b=1,
                    round_agg_a=1, round_agg_b=1,
                    progressive_floor=0.5, progressive_beta=0.5, **k):
    """
    Progressive — Online Mean staleness-aware (méthode originale).

    τ_rel  = max(0, 1 − rB/max(rA,1))
    n_eff  = nB · max(floor, (1−τ_rel)^β)
    θ_new  = (dA·nA·θA + dB·n_eff·θB) / (dA·nA + dB·n_eff)
    """
    dA, dB = float(size_a), float(size_b)
    tau_rel = max(0.0, 1.0 - round_b / max(round_a, 1))
    w = max(progressive_floor, (1.0 - tau_rel) ** progressive_beta)
    n_eff = round_agg_b * w
    denom = dA * round_agg_a + dB * n_eff
    if denom < 1e-9:
        denom = 1.0
    return [(dA * round_agg_a * a + dB * n_eff * b) / denom
            for a, b in zip(pa, pb)]


def agg_spga(pa, pb, round_a, round_b,
             size_a=1, size_b=1,
             spga_beta=0.5, spga_floor=0.5, **k):
    """
    SPGA — Size-Polynomial Gossip Aggregation (méthode originale).

    Corrige le biais du diviseur (deg+1) de D-PSGD pour les échanges
    one-to-one Hegedűs, et utilise le staleness RELATIF.

    τ_rel   = max(0, 1 − rB/max(rA,1))  ∈ [0,1]
    w_stale = max(floor, (1−τ_rel)^β)   ∈ [floor, 1]
    α       = [dB/(dA+dB)] · w_stale
    θ_new   = θA + α·(θB − θA)
    """
    dA, dB = float(size_a), float(size_b)
    tau_rel = max(0.0, 1.0 - round_b / max(round_a, 1))
    w_stale = max(spga_floor, (1.0 - tau_rel) ** spga_beta)
    alpha = (dB / (dA + dB)) * w_stale
    return [a + alpha * (b - a) for a, b in zip(pa, pb)]


# ── Registre ──────────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, Callable] = {
    "simple"       : agg_simple,
    "gossip"       : agg_gossip,
    "fedavg"       : agg_fedavg,
    "staleness_exp": agg_staleness_exp,
    "poly"         : agg_poly,
    # "adpsgd"       : agg_adpsgd,
    # "d2"           : agg_d2,
    "progressive"  : agg_progressive,
    "spga"         : agg_spga,
}


def get_strategy(name: str) -> Callable:
    """Retourne la fonction d'agrégation par son nom."""
    name = name.lower()
    if name not in _REGISTRY:
        available = ", ".join(_REGISTRY.keys())
        raise ValueError(f"Stratégie inconnue : '{name}'. Disponibles : {available}")
    return _REGISTRY[name]


def list_strategies() -> List[str]:
    return list(_REGISTRY.keys())
