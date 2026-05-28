import copy
import random
from typing import Dict, List

import numpy as np
from nodemanager.utils import Configuration, Gbps, PropagationPolicy, SelectionPolicy
from nodemanager.simulation import (
    DiscreteEventSimConfig,
    LatencyConfig,
    run_discrete_event_simulation,
)
import torch

from afl.application.application import Application
from afl.models.architectures import build_model
from afl.aggregation.strategies import get_strategy
from afl.data.datasets import make_dataset


class NodeSimulator:
    def __init__(self, cfg: dict):
        print("Initializing NodeSimulator with configuration...")
        self.cfg = cfg
        self._set_seeds()

    def _set_seeds(self) -> None:
        seed = self.cfg["simulation"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _detect_device(self) -> torch.device:
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        )

    def _build_applications(
        self, node_datasets, test_data, agg_fn, device: torch.device
    ) -> List[Application]:
        sim_cfg = self.cfg["simulation"]
        n = sim_cfg["n_nodes"]
        min_s = sim_cfg.get("min_speed", 1.0)
        max_s = sim_cfg.get("max_speed", 5.0)
        all_ids = list(range(n))

        # Build the global model architecture (uninitialized) to share the same
        # weights structure across nodes. Each node will get a copy of this model.
        model = build_model(self.cfg).to(device)
        td_on_device = (test_data[0].to(device), test_data[1].to(device))

        applications = []
        for i in range(n):
            rng = random.Random(self.cfg["simulation"]["seed"] + i)
            speed = rng.uniform(min_s, max_s)

            ds = node_datasets[i]
            from torch.utils.data import DataLoader

            pin = device.type == "cuda"
            loader = DataLoader(
                ds,
                batch_size=self.cfg["training"]["batch_size"],
                shuffle=True,
                drop_last=False,
                pin_memory=pin,
                num_workers=0,
            )

            # test_data partagées (lecture seule), une seule copie sur device
            td = td_on_device

            app = Application(
                node_id=i,
                model=copy.deepcopy(model),
                loader=loader,
                test_data=td,
                dataset_size=len(ds),
                agg_fn=agg_fn,
                cfg=self.cfg,
                speed=speed,
                rng=rng,
            )

            applications.append(app)
        return applications

    def run(self) -> Dict[str, list]:
        """
        Lance la simulation DES et retourne les métriques par nœud.
        """
        device = self._detect_device()
        strategy_name = self.cfg["aggregation"]["strategy"]
        agg_fn = get_strategy(strategy_name)

        print(f"\n{'═'*70}")
        print(
            f"  Simulation DES  ·  strategy={strategy_name}"
            f"  ·  dataset={self.cfg['data']['name']}"
        )
        print(
            f"  {self.cfg['simulation']['n_nodes']} nœuds"
            f"  ·  {self.cfg['simulation']['n_rounds']} rounds"
            f"  ·  device={device}"
            f"  ·  non-IID={self.cfg['data']['non_iid']}"
        )
        print(f"{'═'*70}\n")

        # Chargement des données
        node_datasets, test_data = make_dataset(self.cfg)
        sizes = [len(d) for d in node_datasets]
        print(f"  Partitions : min={min(sizes)} max={max(sizes)} total={sum(sizes)}")

        # Construction des applications (nœuds)
        applications = self._build_applications(
            node_datasets, test_data, agg_fn, device
        )

        gossip = self.cfg["gossip"]
        conf = Gbps(
            gossip.get("view_size", 4),
            0,
            0,
            SelectionPolicy.OLD,
            PropagationPolicy.PUSHPULL,
            2,
            1,
        )

        print("Creating network configuration...")
        cfg = Configuration(config=conf, config_file="config_sampling.json")
        cfg.create()

        if self.cfg["simulation"].get("custom_latency", False):
            print("Using custom latency function...")
            latency_matrix = generate_latencies(
                nb_nodes=self.cfg["simulation"]["n_nodes"],
                base_latency_ms=self.cfg["simulation"].get("base_latency", 1.0),
                jitter_factor=0.1,
                min_latency_ms=self.cfg["simulation"].get("min_speed", 1.0),
                max_latency_ms=self.cfg["simulation"].get("max_speed", 5.0),
                seed=self.cfg["simulation"]["seed"],
            )
            print(f"Latency matrix (ms): {latency_matrix}")
            latency_config = LatencyConfig(custom_latencies=latency_matrix)
            discrete_event_sim_config = DiscreteEventSimConfig(
                latency_config=latency_config,
            )
        else:
            discrete_event_sim_config = DiscreteEventSimConfig()

        print("Running discrete event simulation...")
        results = run_discrete_event_simulation(
            nb_nodes=self.cfg["simulation"]["n_nodes"],
            applications={self.cfg["application"]["name"]: applications},
            sampling_config=conf,
            config=discrete_event_sim_config,
            multi_thread=False,
            timeout=self.cfg["simulation"].get("timeout_seconds", 3600),
        )

        return {app.node_id: app.metrics for app in applications}


def generate_latencies(
    nb_nodes: int,
    base_latency_ms: float,
    jitter_factor: float = 0.1,
    min_latency_ms: float = 0.5,
    max_latency_ms: float = 5.0,
    seed: int = 42,
) -> Dict[tuple, float]:
    """Generate latency matrix for a given number of nodes.

    Arguments:
        nb_nodes: Number of nodes in the simulation.
        base_latency_ms: Base latency in milliseconds for all node pairs.
        jitter_factor: Factor to apply random jitter to latencies.
        min_latency_ms: Minimum latency in milliseconds.
        max_latency_ms: Maximum latency in milliseconds.
        seed: Random seed for reproducibility.
    Returns:
        A dictionary representing the latency matrix, where keys are tuples of node pairs
        and values are the latency in milliseconds.
    """
    latency_matrix = {}
    for i in range(nb_nodes):
        for j in range(i + 1, nb_nodes):
            random.seed(seed + i * nb_nodes + j)  # Ensure reproducibility per node pair
            speed = random.uniform(min_latency_ms, max_latency_ms % 3)
            node_pair = (f"node_{i}", f"node_{j}")
            jitter = base_latency_ms * jitter_factor * (random.random() - 0.5)
            latency = base_latency_ms + speed
            latency = max(min_latency_ms, min(max_latency_ms, latency))
            latency_matrix[node_pair] = latency

    return latency_matrix
