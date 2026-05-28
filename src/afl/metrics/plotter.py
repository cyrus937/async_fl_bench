"""
Visualisation des résultats de comparaison multi-stratégies.
Reproduit le style de benchmark_async_fl_v3.py avec :
  - Figure 1 : toutes méthodes, accuracy + loss
  - Figure 2 : familles séparées (référence vs P2P+proposées)
  - Figure 3 : focus méthodes proposées vs meilleures références
  - Bandes mean ± std si n_runs > 1
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np

try:
    import scienceplots
    import matplotlib.pyplot as plt
    plt.style.use(["science", "no-latex"])
except ImportError:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

# ── Palette et styles ─────────────────────────────────────────────────────────

COLORS = {
    "simple"       : "#7F77DD",
    "gossip"       : "#1D9E75",
    "fedavg"       : "#D85A30",
    "staleness_exp": "#378ADD",
    "poly"         : "#993556",
    "adpsgd"       : "#BA7517",
    "d2"           : "#5F5E5A",
    "progressive"  : "#FFB400",
    "spga"         : "#E24B4A",
}

_REF_STRATEGIES  = ["simple", "gossip", "fedavg", "staleness_exp", "poly"]
_P2P_STRATEGIES  = ["adpsgd", "d2"]
_PROP_STRATEGIES = ["progressive", "spga"]

_FAMILY = {s: "Référence" for s in _REF_STRATEGIES}
_FAMILY.update({s: "P2P littérature" for s in _P2P_STRATEGIES})
_FAMILY.update({s: "Proposée" for s in _PROP_STRATEGIES})


def _lw(strategy: str) -> float:
    return 2.5 if strategy in _PROP_STRATEGIES else 1.6


def _ls(strategy: str) -> str:
    return "--" if strategy == "simple" else "-"


def _zo(strategy: str) -> int:
    return 5 if strategy in _PROP_STRATEGIES else (3 if strategy in _P2P_STRATEGIES else 2)


# ── Types de données ──────────────────────────────────────────────────────────

class StrategyStats:
    """Statistiques multi-runs pour une stratégie."""

    def __init__(self, runs_acc: List[np.ndarray], runs_loss: List[np.ndarray]):
        self.runs_acc  = np.stack(runs_acc)   # (n_runs, n_rounds)
        self.runs_loss = np.stack(runs_loss)

        self.mean_acc  = self.runs_acc.mean(0)
        self.std_acc   = self.runs_acc.std(0)
        self.mean_loss = self.runs_loss.mean(0)
        self.std_loss  = self.runs_loss.std(0)

        self.final_acc  = float(self.mean_acc[-1])
        self.final_loss = float(self.mean_loss[-1])
        self.max_acc    = float(self.mean_acc.max())


# ── Fonctions de tracé ────────────────────────────────────────────────────────

def _plot_curve(ax, rounds, stats: StrategyStats, strategy: str,
                metric: str = "acc") -> None:
    """Trace une courbe mean ± std pour une stratégie."""
    c  = COLORS.get(strategy, "#888888")
    lw = _lw(strategy)
    ls = _ls(strategy)
    zo = _zo(strategy)

    mean = stats.mean_acc  if metric == "acc" else stats.mean_loss
    std  = stats.std_acc   if metric == "acc" else stats.std_loss

    ax.plot(rounds, mean, label=strategy, color=c, lw=lw, ls=ls, zorder=zo)
    if std.max() > 1e-6:  # bandes uniquement si n_runs > 1
        ax.fill_between(rounds, mean - std, mean + std,
                        color=c, alpha=0.15, zorder=zo - 1)


def _finalize_ax(ax, ylabel: str, title: str, ylim: Optional[tuple] = None) -> None:
    ax.set_xlabel("Round", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)
    if ylim:
        ax.set_ylim(*ylim)


def _suptitle(cfg: dict, n_runs: int) -> str:
    sim = cfg["simulation"]
    dc  = cfg["data"]
    suffix = f"  ·  {n_runs} run{'s' if n_runs > 1 else ''}" if n_runs > 1 else ""
    return (
        f"{dc['name'].upper()}  ·  {sim['n_nodes']} nœuds"
        f"  ·  {sim['n_rounds']} rounds"
        f"  ·  Non-IID={dc['non_iid']} α={dc['dirichlet_alpha']}"
        f"  ·  speed [{sim['min_speed']}–{sim['max_speed']}]{suffix}"
    )


# ── Figures principales ───────────────────────────────────────────────────────

def plot_all(
    all_stats: Dict[str, StrategyStats],
    cfg: dict,
    out_dir: str,
) -> None:
    """Génère les 3 figures de comparaison."""
    os.makedirs(out_dir, exist_ok=True)
    n_runs   = max(s.runs_acc.shape[0] for s in all_stats.values())
    n_rounds = cfg["simulation"]["n_rounds"]
    rounds   = np.arange(1, n_rounds + 1)
    ds       = cfg["data"]["name"]
    noniid   = cfg["data"]["non_iid"]
    tag      = f"{ds}_{'noniid' if noniid else 'iid'}"
    sup      = _suptitle(cfg, n_runs)

    # ── Figure 1 : Toutes méthodes ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Toutes méthodes\n{sup}", fontsize=9)

    for strategy, stats in all_stats.items():
        _plot_curve(axes[0], rounds, stats, strategy, "acc")
        _plot_curve(axes[1], rounds, stats, strategy, "loss")

    _finalize_ax(axes[0], "Accuracy",  "Accuracy (moy. nœuds)", ylim=(0, 1.05))
    _finalize_ax(axes[1], "Loss CE",   "Loss (moy. nœuds)")
    plt.tight_layout()
    _save(fig, out_dir, f"01_{tag}_all.png")

    # ── Figure 2 : Par famille ────────────────────────────────────────────────
    ref_keys  = [k for k in _REF_STRATEGIES  if k in all_stats]
    p2p_keys  = [k for k in _P2P_STRATEGIES  if k in all_stats]
    prop_keys = [k for k in _PROP_STRATEGIES if k in all_stats]
    other_keys = [k for k in all_stats if k not in ref_keys + p2p_keys + prop_keys]

    families = [
        (ref_keys,          "Méthodes de référence"),
        (p2p_keys + prop_keys + other_keys, "P2P + Proposées"),
    ]
    families = [(ks, lbl) for ks, lbl in families if ks]

    if len(families) == 2:
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(f"Par famille\n{sup}", fontsize=9)
        for row, (keys, label) in enumerate(families):
            for strategy in keys:
                stats = all_stats[strategy]
                _plot_curve(axes[row][0], rounds, stats, strategy, "acc")
                _plot_curve(axes[row][1], rounds, stats, strategy, "loss")
            _finalize_ax(axes[row][0], "Accuracy",
                         f"{label} — Accuracy", ylim=(0, 1.05))
            _finalize_ax(axes[row][1], "Loss CE",
                         f"{label} — Loss")
        plt.tight_layout()
        _save(fig, out_dir, f"02_{tag}_families.png")

    # ── Figure 3 : Focus proposées ────────────────────────────────────────────
    focus_keys = (
        ["simple"]
        + [k for k in ["staleness_exp", "poly"] if k in all_stats]
        + [k for k in _P2P_STRATEGIES if k in all_stats]
        + prop_keys
    )
    focus_keys = [k for k in focus_keys if k in all_stats]

    if len(focus_keys) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Focus méthodes proposées vs sélection\n{sup}", fontsize=9)
        for strategy in focus_keys:
            stats = all_stats[strategy]
            _plot_curve(axes[0], rounds, stats, strategy, "acc")
            _plot_curve(axes[1], rounds, stats, strategy, "loss")
        _finalize_ax(axes[0], "Accuracy", "Accuracy", ylim=(0, 1.05))
        _finalize_ax(axes[1], "Loss CE",  "Loss CE")
        plt.tight_layout()
        _save(fig, out_dir, f"03_{tag}_focus.png")

    # ── Tableau récapitulatif terminal ────────────────────────────────────────
    _print_table(all_stats, ds, noniid, n_runs)


def _save(fig, out_dir: str, fname: str) -> None:
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def _print_table(
    all_stats: Dict[str, StrategyStats],
    ds: str,
    noniid: bool,
    n_runs: int,
) -> None:
    label = f"{ds.upper()} ({'non-IID' if noniid else 'IID'})"
    std_suffix = f"  [{n_runs} runs]" if n_runs > 1 else ""

    print(f"\n{'═'*68}")
    print(f"  Résultats finaux — {label}{std_suffix}")
    print(f"{'═'*68}")
    hdr = f"  {'Stratégie':<20} {'Famille':<18} {'Acc finale':>10}"
    if n_runs > 1:
        hdr += f" {'± std':>7}"
    hdr += f" {'Loss':>8} {'Acc max':>8}"
    print(hdr)
    print(f"  {'─'*64}")

    for rank, (strategy, stats) in enumerate(
        sorted(all_stats.items(), key=lambda x: -x[1].final_acc), 1
    ):
        fam = _FAMILY.get(strategy, "Autre")
        line = (f"  {rank}. {strategy:<18} {fam:<18}"
                f" {stats.final_acc:>10.4f}")
        if n_runs > 1:
            line += f" {stats.std_acc[-1]:>7.4f}"
        line += f" {stats.final_loss:>8.4f} {stats.max_acc:>8.4f}"
        if rank == 1:
            line += "  ◄"
        print(line)

    print(f"{'═'*68}\n")
