#!/usr/bin/env python3
"""
run.py — Point d'entrée unique du benchmark AFL.

aggregation.strategy accepte :
  "all"                    → toutes les méthodes
  "spga"                   → une seule
  [spga, progressive, d2]  → liste YAML
  "[spga,progressive]"     → liste via --set
"""
from __future__ import annotations
import argparse, copy, json, multiprocessing, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import yaml

from afl.aggregation.strategies import list_strategies
from afl.metrics.plotter import StrategyStats, plot_all
from afl.metrics.tracker import aggregate_metrics, print_summary
from afl.simulation.node_simulator import NodeSimulator
from afl.simulation.sync_simulator import SyncSimulator


def _make_simulator(cfg: dict):
    """Retourne le simulateur adapté au mode configuré."""
    mode = cfg["simulation"].get("mode", "async").lower()
    if mode == "sync":
        return SyncSimulator(cfg)
    if mode == "async":
        return NodeSimulator(cfg)
    raise ValueError(f"simulation.mode inconnu : '{mode}'. Valeurs : async | sync")


def resolve_strategies(raw) -> list:
    if raw is None or raw == "all":
        return list_strategies()
    if isinstance(raw, list):
        return [s.strip() for s in raw]
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        return [x.strip() for x in s[1:-1].split(",") if x.strip()]
    return [s]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def apply_set(cfg, key_value):
    key, _, raw_val = key_value.partition("=")
    parts = key.strip().split(".")
    if raw_val.startswith("[") and raw_val.endswith("]"):
        val = [x.strip() for x in raw_val[1:-1].split(",") if x.strip()]
    else:
        try:    val = int(raw_val)
        except ValueError:
            try: val = float(raw_val)
            except ValueError:
                val = {"true": True, "false": False}.get(raw_val.lower(), raw_val)
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = val
    return cfg


def run_experiment(cfg):
    strategies = resolve_strategies(cfg["aggregation"].get("strategy", "all"))
    n_runs     = int(cfg["output"].get("n_runs", 1))
    out_dir    = cfg["output"].get("results_dir", "results")
    n_rounds   = cfg["simulation"]["n_rounds"]
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  AFL Benchmark · {cfg['data']['name'].upper()}")
    print(f"  {len(strategies)} stratégie(s) · {n_runs} run(s) · "
          f"{n_rounds} rounds · {cfg['simulation']['n_nodes']} nœuds")
    print(f"  Non-IID={cfg['data']['non_iid']} α={cfg['data']['dirichlet_alpha']} · "
          f"speed [{cfg['simulation']['min_speed']}–{cfg['simulation']['max_speed']}]x")
    print(f"{'='*70}\n")

    all_stats = {}
    for strategy in strategies:
        runs_acc, runs_loss = [], []
        print(f"  ▶  {strategy}" + (f"  ({n_runs} runs)" if n_runs > 1 else ""))
        for run_idx in range(n_runs):
            cfg_run = copy.deepcopy(cfg)
            cfg_run["aggregation"]["strategy"] = strategy
            cfg_run["simulation"]["seed"] = cfg["simulation"]["seed"] + run_idx
            t0 = time.time()
            results = _make_simulator(cfg_run).run()
            elapsed = time.time() - t0
            agg = aggregate_metrics(results, n_rounds)
            runs_acc.append(agg["accuracy"])
            runs_loss.append(agg["loss"])
            if n_runs > 1:
                print(f"     run {run_idx+1}/{n_runs} "
                      f"acc={agg['accuracy'][-1]:.4f} "
                      f"loss={agg['loss'][-1]:.4f} ({elapsed:.1f}s)")
        stats = StrategyStats(runs_acc, runs_loss)
        all_stats[strategy] = stats
        if n_runs == 1:
            print_summary({"accuracy": stats.mean_acc, "loss": stats.mean_loss},
                          strategy, n_rounds)

    if cfg["output"].get("plot", True):
        print("\n  Génération des figures...")
        plot_all(all_stats, cfg, out_dir)

    if cfg["output"].get("save_metrics", True):
        _save(all_stats, cfg, out_dir)


def _save(all_stats, cfg, out_dir):
    ds = cfg["data"]["name"]
    tag = f"{ds}_{'noniid' if cfg['data']['non_iid'] else 'iid'}"
    path = os.path.join(out_dir, f"{tag}_metrics.json")
    payload = {
        "config": cfg,
        "results": {
            s: {"mean_acc": st.mean_acc.tolist(), "std_acc": st.std_acc.tolist(),
                "mean_loss": st.mean_loss.tolist(), "std_loss": st.std_loss.tolist(),
                "n_runs": int(st.runs_acc.shape[0])}
            for s, st in all_stats.items()
        }
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Métriques → {path}")


def _worker(cfg): run_experiment(cfg)


def main():
    p = argparse.ArgumentParser(description="AFL Benchmark")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", action="append", default=[], metavar="k=v")
    p.add_argument("--parallel", nargs="+", metavar="config[:k=v...]")
    args = p.parse_args()

    if args.parallel:
        base = load_config(args.config)
        for kv in args.set:
            base = apply_set(base, kv)
        configs = []
        for spec in args.parallel:
            parts = spec.split(":")
            cfg = deep_merge(base, load_config(parts[0]))
            for kv in parts[1:]:
                cfg = apply_set(cfg, kv)
            configs.append(cfg)
        print(f"\n  Lancement de {len(configs)} expériences en parallèle...")
        try: multiprocessing.set_start_method("spawn", force=False)
        except RuntimeError: pass
        procs = [multiprocessing.Process(target=_worker, args=(c,)) for c in configs]
        for proc in procs: proc.start()
        for proc in procs: proc.join()
        return

    cfg = load_config(args.config)
    for kv in args.set:
        cfg = apply_set(cfg, kv)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
