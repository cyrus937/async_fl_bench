"""
Simulateur synchrone — protocole Hegedűs avec barrières globales et file FIFO.

Protocole pour chaque round t :

  ┌─ PHASE TRAIN (barrière globale) ─────────────────────────────────────────
  │  ∀i séquentiellement : θ_i ← SGD(θ_i)
  │  → tous les nœuds au même round avant de passer à la comm
  └──────────────────────────────────────────────────────────────────────────

  ┌─ PHASE COMM (n_agg_per_round sous-rounds) ───────────────────────────────
  │  pour k = 1..n_agg_per_round :
  │
  │    Étape 1 — Remplissage initial (séquentiel, ordre aléatoire fixé)
  │      ∀i FREE dans order_k :
  │        si rand() < comm_prob :
  │          j ← gossip_view(i).sample()
  │          params_i_before ← snapshot(θ_i)   ← capturé au moment de l'envoi
  │          queue.push(REQUEST(i→j, params_i_before, meta_i))
  │          i.state ← WAITING
  │
  │    Étape 2 — Traitement FIFO jusqu'à queue vide
  │      msg ← queue.pop()
  │
  │      REQUEST(i→j, params_i_before) :
  │        j FREE :
  │          params_j_before ← snapshot(θ_j)   ← capturé AVANT d'agréger
  │          meta_j          ← meta(j)
  │          j.apply_agg(params_j_before, params_i_before)
  │          j reste FREE
  │          queue.push(PARAMS(j→i, params_j_before, meta_j))
  │        j WAITING :
  │          queue.push(REJECT(j→i))
  │
  │      PARAMS(j→i, params_j_before) :
  │        params_i_now ← snapshot(θ_i)         ← θ_i n'a pas bougé (WAITING)
  │        i.apply_agg(params_i_now, params_j_before)
  │        i.state ← FREE
  │
  │      REJECT(j→i) :
  │        i.state ← FREE
  │
  │    Fin sous-round k : queue vide → passer au sous-round k+1
  └──────────────────────────────────────────────────────────────────────────

  ÉVALUATION : ∀i → record_metrics()

Propriété :
  · τ = 0 toujours (tous les nœuds au même round lors des échanges)
  · params_j_before transportés dans PARAMS = état de j AVANT son agrégation
    → i voit exactement l'état de j du sous-round précédent ou du début de
      ce sous-round (jamais un état post-agrégation de j dans le même échange)
"""
from __future__ import annotations

import random
import time
from collections import deque
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from afl.aggregation.strategies import get_strategy
from afl.data.datasets import make_dataset
from afl.gossip.sampler import GossipSampler
from afl.models.architectures import build_model
from afl.simulation.node import Node, NodeState
from afl.simulation.protocol import Message, MsgType


class SyncSimulator:
    """
    Simulateur synchrone.
    Interface identique à Simulator : sim.run() → Dict[int, List[dict]]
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

    def _build_nodes(self, node_datasets, test_data, agg_fn, device) -> List[Node]:
        cfg = self.cfg
        n   = cfg["simulation"]["n_nodes"]
        pin = (device.type == "cuda")
        td_on_device = (test_data[0].to(device), test_data[1].to(device))

        nodes = []
        for i in range(n):
            node_rng = random.Random(cfg["simulation"]["seed"] + i)
            model    = build_model(cfg).to(device)
            loader   = DataLoader(
                node_datasets[i],
                batch_size=cfg["training"]["batch_size"],
                shuffle=True, drop_last=False,
                pin_memory=pin, num_workers=0,
            )
            gossip = GossipSampler(
                node_id=i,
                all_ids=list(range(n)),
                view_size=cfg["gossip"]["view_size"],
                interval=cfg["gossip"]["interval"],
                rng=node_rng,
            )
            td   = td_on_device
            node = Node(
                node_id=i, model=model, loader=loader,
                test_data=td, dataset_size=len(node_datasets[i]),
                agg_fn=agg_fn, cfg=cfg, gossip=gossip,
                speed=1.0, rng=node_rng,
            )
            nodes.append(node)

        peers = {nd.node_id: nd for nd in nodes}
        for nd in nodes:
            nd.set_peers(peers)
        return nodes

    # ── Boucle principale ─────────────────────────────────────────────────────

    def run(self) -> Dict[int, List[dict]]:
        device   = self._detect_device()
        strategy = self.cfg["aggregation"]["strategy"]
        agg_fn   = get_strategy(strategy)
        n_rounds  = self.cfg["simulation"]["n_rounds"]
        n_agg     = self.cfg["simulation"]["n_agg_per_round"]
        comm_prob = self.cfg["simulation"].get("comm_prob", 0.8)
        n         = self.cfg["simulation"]["n_nodes"]

        # RNG global pour l'ordre des nœuds à chaque sous-round
        rng = random.Random(self.cfg["simulation"]["seed"])

        print(f"\n{'═'*70}")
        print(f"  Simulation SYNC  ·  strategy={strategy}"
              f"  ·  dataset={self.cfg['data']['name']}")
        print(f"  {n} nœuds  ·  {n_rounds} rounds  ·  {n_agg} agg/round"
              f"  ·  device={device}")
        print(f"  Non-IID={self.cfg['data']['non_iid']}"
              f"  α={self.cfg['data']['dirichlet_alpha']}"
              f"  comm_prob={comm_prob}")
        print(f"{'═'*70}\n")

        node_datasets, test_data = make_dataset(self.cfg)
        sizes = [len(d) for d in node_datasets]
        print(f"  Partitions : min={min(sizes)} max={max(sizes)} total={sum(sizes)}")

        nodes     = self._build_nodes(node_datasets, test_data, agg_fn, device)
        peers_map = {nd.node_id: nd for nd in nodes}

        for nd in nodes:
            nd.gossip.start()

        t0_wall = time.time()
        step    = max(1, n_rounds // 10)

        # ── Boucle par round ──────────────────────────────────────────────────
        for t in range(n_rounds):

            # ── PHASE TRAIN (barrière globale) ────────────────────────────────
            for nd in nodes:
                nd.train_step()

            # ── PHASE COMM (n_agg sous-rounds) ────────────────────────────────
            for _k in range(n_agg):
                self._run_sub_round(nodes, peers_map, rng, comm_prob)

            # ── ÉVALUATION ────────────────────────────────────────────────────
            for nd in nodes:
                nd.record_metrics()

            if (t + 1) % step == 0 or (t + 1) == n_rounds:
                self._print_progress(nodes, t + 1, n_rounds)

        for nd in nodes:
            nd.gossip.stop()

        print(f"\n  Terminé en {time.time() - t0_wall:.1f}s")
        return {nd.node_id: nd.metrics for nd in nodes}

    # ── Sous-round avec file FIFO ─────────────────────────────────────────────

    def _run_sub_round(
        self,
        nodes     : List[Node],
        peers_map : Dict[int, Node],
        rng       : random.Random,
        comm_prob : float,
    ) -> None:
        """
        Exécute un sous-round de communication via file FIFO.

        Étape 1 : tous les nœuds FREE tentent d'envoyer un REQUEST.
        Étape 2 : traitement FIFO — chaque message peut en générer d'autres,
                  qui sont ajoutés en fin de file.
        Fin     : file vide → sous-round terminé.
        """
        queue : deque[Message] = deque()

        # Remettre tous les nœuds en FREE pour ce sous-round
        for nd in nodes:
            nd.state        = NodeState.FREE
            nd.pending_peer = None
            nd.wait_ticks   = 0

        # ── Étape 1 : remplissage initial ─────────────────────────────────────
        order = list(range(len(nodes)))
        rng.shuffle(order)

        for i in order:
            nd = nodes[i]
            if nd.state != NodeState.FREE:
                continue
            if nd.rng.random() >= comm_prob:
                continue

            view = nd.gossip.get_view()
            if not view:
                continue

            peer_id = nd.rng.choice(view)
            if peer_id not in peers_map:
                continue

            # Capture params_i AVANT tout échange (état envoyé dans REQUEST)
            params_i = nd._current_params()
            meta_i   = nd._current_meta()

            queue.append(Message(
                type=MsgType.REQUEST,
                sender_id=nd.node_id,
                target_id=peer_id,
                params=params_i,
                meta=meta_i,
            ))
            nd.state        = NodeState.WAITING
            nd.pending_peer = peer_id

        # ── Étape 2 : traitement FIFO ─────────────────────────────────────────
        while queue:
            msg = queue.popleft()

            if msg.type == MsgType.REQUEST:
                self._handle_request(msg, nodes, peers_map, queue)

            elif msg.type == MsgType.PARAMS:
                self._handle_params(msg, peers_map)

            elif msg.type == MsgType.REJECT:
                self._handle_reject(msg, peers_map)

    # ── Gestionnaires de messages ─────────────────────────────────────────────

    def _handle_request(
        self,
        msg       : Message,
        nodes     : List[Node],
        peers_map : Dict[int, Node],
        queue     : deque,
    ) -> None:
        """
        REQUEST(i → j, params_i_before) :

          j FREE :
            params_j_before ← snapshot(θ_j) AVANT agrégation
            j.apply_agg(params_j_before, params_i_before)   → j mis à jour
            j reste FREE
            queue ← PARAMS(j→i, params_j_before, meta_j)

          j WAITING :
            queue ← REJECT(j→i)
        """
        j_id = msg.target_id
        if j_id not in peers_map:
            return

        nd_j = peers_map[j_id]

        if nd_j.state == NodeState.FREE:
            # Capture params_j AVANT que j agrège
            params_j_before = nd_j._current_params()
            meta_j          = nd_j._current_meta()

            # j agrège les params de i (reçus dans REQUEST), j reste FREE
            nd_j.apply_aggregation(
                params_self=params_j_before,
                params_other=msg.params,
                meta_other=msg.meta,
            )
            nd_j._agg_since_train += 1

            # j envoie PARAMS à i avec params_j_before (état PRE-agrégation de j)
            queue.append(Message(
                type=MsgType.PARAMS,
                sender_id=j_id,
                target_id=msg.sender_id,
                params=params_j_before,
                meta=meta_j,
            ))

        else:
            # j est WAITING → REJECT
            queue.append(Message(
                type=MsgType.REJECT,
                sender_id=j_id,
                target_id=msg.sender_id,
            ))

    def _handle_params(self, msg: Message, peers_map: Dict[int, Node]) -> None:
        """
        PARAMS(j→i, params_j_before) :
          i était WAITING → θ_i n'a pas bougé depuis l'envoi du REQUEST
          params_i_now ← snapshot(θ_i)
          i.apply_agg(params_i_now, params_j_before)
          i.state ← FREE
        """
        i_id = msg.target_id
        if i_id not in peers_map:
            return

        nd_i = peers_map[i_id]

        # i était WAITING : son modèle n'a pas été modifié depuis le REQUEST
        params_i_now = nd_i._current_params()

        nd_i.apply_aggregation(
            params_self=params_i_now,
            params_other=msg.params,
            meta_other=msg.meta,
        )
        nd_i._agg_since_train += 1
        nd_i.state        = NodeState.FREE
        nd_i.pending_peer = None

    def _handle_reject(self, msg: Message, peers_map: Dict[int, Node]) -> None:
        """REJECT(j→i) : i passe FREE, aucune agrégation."""
        i_id = msg.target_id
        if i_id not in peers_map:
            return
        nd_i = peers_map[i_id]
        nd_i.state        = NodeState.FREE
        nd_i.pending_peer = None

    # ── Affichage ─────────────────────────────────────────────────────────────

    def _print_progress(self, nodes: List[Node], t: int, n_rounds: int) -> None:
        accs   = [nd.metrics[-1]["accuracy"] for nd in nodes if nd.metrics]
        losses = [nd.metrics[-1]["loss"]     for nd in nodes if nd.metrics]
        if not accs:
            return
        print(
            f"  round={t:4d}/{n_rounds}"
            f"  acc_mean={sum(accs)/len(accs):.4f}"
            f"  acc_std={float(np.std(accs)):.4f}"
            f"  loss_mean={sum(losses)/len(losses):.4f}"
        )
