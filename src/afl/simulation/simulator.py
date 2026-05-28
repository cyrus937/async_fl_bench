"""
Simulateur par événements discrets (DES).

Principe :
  Un tas (heapq) contient les prochains événements de chaque nœud,
  triés par temps simulé. À chaque itération, on traite l'événement
  le plus tôt, on exécute l'action correspondante, puis on planifie
  le prochain événement pour ce nœud.

Asynchronisme :
  Chaque nœud i a une vitesse speed_i ~ U(min_speed, max_speed).
  L'intervalle entre deux événements consécutifs est 1/speed_i.
  Un nœud rapide (speed=5) planifie son prochain événement 5× plus
  tôt qu'un nœud lent (speed=1).

Gossip (vraiment asynchrone) :
  Les GossipSamplers tournent en threads background indépendants.
  Quand un nœud consulte sa vue pour choisir un pair, il obtient
  l'état courant du sampler, qui a pu changer depuis le dernier
  événement — c'est la seule source de non-déterminisme résiduel.
"""
from __future__ import annotations

import copy
import heapq
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from afl.aggregation.strategies import get_strategy
from afl.data.datasets import make_dataset
from afl.gossip.sampler import GossipSampler
from afl.models.architectures import build_model
from afl.simulation.events import Event, EventType
from afl.simulation.node import Node


class Simulator:
    """
    Simulateur DES pour l'apprentissage fédéré décentralisé asynchrone.

    Usage
    -----
    sim = Simulator(cfg)
    results = sim.run()
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._set_seeds()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _set_seeds(self) -> None:
        seed = self.cfg["simulation"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _detect_device(self) -> torch.device:
        return torch.device(
            "cuda" if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps")
                  and torch.backends.mps.is_available()
                  else "cpu")
        )

    def _build_nodes(
        self,
        node_datasets,
        test_data,
        agg_fn,
        device: torch.device,
    ) -> List[Node]:
        sim_cfg = self.cfg["simulation"]
        n = sim_cfg["n_nodes"]
        min_s = sim_cfg.get("min_speed", 1.0)
        max_s = sim_cfg.get("max_speed", 5.0)
        all_ids = list(range(n))

        # Build the global model architecture (uninitialized) to share the same
        # weights structure across nodes. Each node will get a copy of this model.
        model = build_model(self.cfg).to(device)
        td_on_device = (test_data[0].to(device), test_data[1].to(device))

        nodes = []
        for i in range(n):
            rng = random.Random(self.cfg["simulation"]["seed"] + i)
            speed = rng.uniform(min_s, max_s)

            
            ds = node_datasets[i]
            from torch.utils.data import DataLoader
            pin = (device.type == "cuda")
            loader = DataLoader(
                ds,
                batch_size=self.cfg["training"]["batch_size"],
                shuffle=True,
                drop_last=False,
                pin_memory=pin,
                num_workers=0,
            )

            gossip = GossipSampler(
                node_id=i,
                all_ids=all_ids,
                view_size=self.cfg["gossip"]["view_size"],
                interval=self.cfg["gossip"]["interval"],
                rng=rng,
            )

            # test_data partagées (lecture seule), une seule copie sur device
            td = td_on_device

            node = Node(
                node_id=i,
                model=copy.deepcopy(model),
                loader=loader,
                test_data=td,
                dataset_size=len(ds),
                agg_fn=agg_fn,
                cfg=self.cfg,
                gossip=gossip,
                speed=speed,
                rng=rng,
            )
            nodes.append(node)

        # Injection des références croisées
        peers = {nd.node_id: nd for nd in nodes}
        for nd in nodes:
            nd.set_peers(peers)

        return nodes

    # ── Boucle DES ────────────────────────────────────────────────────────────

    def run(self) -> Dict[str, list]:
        """
        Lance la simulation DES et retourne les métriques par nœud.
        """
        device = self._detect_device()
        strategy_name = self.cfg["aggregation"]["strategy"]
        agg_fn = get_strategy(strategy_name)

        print(f"\n{'═'*70}")
        print(f"  Simulation DES  ·  strategy={strategy_name}"
              f"  ·  dataset={self.cfg['data']['name']}")
        print(f"  {self.cfg['simulation']['n_nodes']} nœuds"
              f"  ·  {self.cfg['simulation']['n_rounds']} rounds"
              f"  ·  device={device}"
              f"  ·  non-IID={self.cfg['data']['non_iid']}")
        print(f"{'═'*70}\n")

        # Chargement des données
        node_datasets, test_data = make_dataset(self.cfg)
        sizes = [len(d) for d in node_datasets]
        print(f"  Partitions : min={min(sizes)} max={max(sizes)} total={sum(sizes)}")

        # Construction des nœuds
        nodes = self._build_nodes(node_datasets, test_data, agg_fn, device)
        finished_nodes = [False] * len(nodes)

        # Démarrage des gossip samplers (threads background)
        for nd in nodes:
            nd.gossip.start()

        # Initialisation du tas DES
        # Chaque nœud démarre avec un événement COMMUNICATE à t=0
        # décalé légèrement pour éviter les égalités parfaites
        heap: list[Event] = []
        for nd in nodes:
            # t0 = nd.rng.uniform(0.0, 0.01)  # léger jitter initial
            t0 = 0.0  # pas de jitter initial --- IGNORE ---
            heapq.heappush(heap, Event(t0, nd.node_id, EventType.TRAIN))

        n_rounds = self.cfg["simulation"]["n_rounds"]
        peers_dict = {nd.node_id: nd for nd in nodes}

        t0_wall = time.time()
        processed = 0
        current_time = 0.0

        def _schedule_next_event(node: Node, base_time: float) -> None:
            if node.round >= n_rounds:
                return

            dt = 1.0 / node.speed
            etype = EventType.TRAIN if node.ready_to_train else EventType.COMMUNICATE
            heapq.heappush(
                heap,
                Event(base_time + dt, node.node_id, etype),
            )

        # ── Boucle principale ────────────────────────────────────────────────
        while True:
            if not heap:
                unfinished_nodes = [node for node in nodes if node.round < n_rounds]
                if not unfinished_nodes:
                    break
                for node in unfinished_nodes:
                    _schedule_next_event(node, current_time)
            
            # print(f"All events in heap: {[f'{e.time:.2f}:{e.node_id}:{e.etype.name}' for e in heap]}")  # Debug

            event = heapq.heappop(heap)
            current_time = event.time
            nd = peers_dict[event.node_id]

            # Une fois n_rounds atteints, le nœud ne s'entraîne plus et
            # n'initie plus de communication, mais il peut encore traiter des
            # messages en vol pour finaliser toutes les agrégations.
            if nd.round >= n_rounds and event.etype == EventType.TRAIN and not nd.finished:
                nd.record_metrics()
                self._print_progress(nd, n_rounds)
                nd.finished = True
                processed += 1
                continue
            if nd.finished:
                processed += 1
                continue

            if event.etype == EventType.AGGREGATE:
                # Traiter le message reçu (si applicable)
                if event.message and nd.round <= n_rounds:
                    response = nd.receive_message(event.message)
                    if response:
                        # Simuler la latence de communication
                        dt = 1.0 / nd.speed
                        arrival_time = event.time + dt
                        response.arrival_time = arrival_time

                        # Planifier la réception du message de réponse
                        if finished_nodes[response.receiver_id]:
                            pass
                        else:
                            heapq.heappush(
                                heap,
                                Event(arrival_time, response.receiver_id, EventType.AGGREGATE, response),
                            )
                    if nd.round < n_rounds:
                        _schedule_next_event(nd, event.time)

            if event.etype == EventType.COMMUNICATE:
                message = nd.try_communicate()
                comm = False
                if message:
                    # Simuler la latence de communication
                    dt = 1.0 / nd.speed
                    arrival_time = event.time + dt
                    message.arrival_time = arrival_time

                    # Planifier la réception du message
                    if finished_nodes[message.receiver_id]:
                        pass
                    else:
                        heapq.heappush(
                            heap,
                            Event(arrival_time, message.receiver_id, EventType.AGGREGATE, message),
                        )
                    comm = True

                # Entraîner si assez d'agrégations accumulées
                # if nd.ready_to_train:
                #     if nd.round > 0:
                #         nd.record_metrics()
                #         self._print_progress(nd, n_rounds)
                #     nd.train_step()
                    # self._print_progress_train(nd, n_rounds)
                    # nd.record_metrics()
                    # self._print_progress(nd, n_rounds)

                # Planifier le prochain événement de ce nœud
                if nd.round < n_rounds:
                    _schedule_next_event(nd, event.time)
            
            if event.etype == EventType.TRAIN:
                if nd.round > 0:
                    nd.record_metrics()
                    self._print_progress(nd, n_rounds)

                nd.train_step()
                # self._print_progress_train(nd, n_rounds)
                # nd.record_metrics()
                # self._print_progress(nd, n_rounds)

                # Planifier le prochain événement de ce nœud
                _schedule_next_event(nd, event.time)

            processed += 1

        # ── Nettoyage ────────────────────────────────────────────────────────
        for nd in nodes:
            nd.gossip.stop()
        
        for nd in nodes:
            if nd.round >= n_rounds and not nd.finished:
                nd.record_metrics()
                self._print_progress(nd, n_rounds)

        # for nd in nodes:
        #     if nd.round >= n_rounds and (
        #         not nd.metrics or nd.metrics[-1].get("round") != nd.round
        #     ):
        #         nd.record_metrics()
        #         self._print_progress(nd, n_rounds)

        elapsed = time.time() - t0_wall
        print(f"\n  Terminé en {elapsed:.1f}s  ({processed} événements traités)")

        return {nd.node_id: nd.metrics for nd in nodes}

    # ── Utilitaires ───────────────────────────────────────────────────────────

    def _print_progress(self, nd: Node, n_rounds: int) -> None:
        step = max(1, n_rounds // 10)
        # step = 1
        if nd.round % step == 0 or nd.round == n_rounds:
            m = nd.metrics[-1] if nd.metrics else {}
            print(
                f"  node={nd.node_id:2d}"
                f"  round={nd.round:4d}/{n_rounds}"
                f"  acc={m.get('accuracy', 0):.3f}"
                f"  loss={m.get('loss', 0):.4f}"
                f"  speed={nd.speed:.1f}x"
            )
    
    def _print_progress_train(self, nd: Node, n_rounds: int) -> None:
        print(  f"  TRAIN:"
                f"  node={nd.node_id:2d}"
                f"  round={nd.round:4d}/{n_rounds}"
                f"  speed={nd.speed:.1f}x"
            )
