"""
Nœud d'apprentissage fédéré décentralisé.

Protocole Hegedűs (même logique async et sync) :

  REQUEST(i → j, params_i_before) :
    j FREE    → capture params_j_before, agg(j, params_i_before),
                j reste FREE, envoyer PARAMS(params_j_before)
    j WAITING → envoyer REJECT

  PARAMS(j → i, params_j_before) :
    agg(i, params_j_before), i passe FREE

  REJECT(j → i) :
    i passe FREE

Clé : les params transportés dans les messages sont capturés
AVANT toute agrégation du nœud émetteur.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from afl.gossip.sampler import GossipSampler
from afl.simulation.message import Message, MessageType
from afl.simulation.optim_utils import build_optimizer_and_scheduler


class NodeState:
    FREE    = "free"
    WAITING = "waiting"   # a envoyé un REQUEST, attend PARAMS ou REJECT


class Node:
    def __init__(
        self,
        node_id      : int,
        model        : nn.Module,
        loader       : DataLoader,
        test_data    : Tuple[torch.Tensor, torch.Tensor],
        dataset_size : int,
        agg_fn       : Callable,
        cfg          : dict,
        gossip       : GossipSampler,
        speed        : float,
        rng          : random.Random,
    ):
        self.node_id      = node_id
        self.model        = model
        self.loader       = loader
        self.dataset_size = dataset_size
        self.agg_fn       = agg_fn
        self.cfg          = cfg
        self.gossip       = gossip
        self.speed        = speed
        self.rng          = rng
        self.device       = next(model.parameters()).device

        self._test_X, self._test_y = test_data
        self._iter = iter(loader)

        self.optim, self.scheduler = build_optimizer_and_scheduler(model, cfg)
        self.criterion = nn.CrossEntropyLoss()

        # État protocole Hegedűs
        self.round             : int           = 0
        self.state             : str           = NodeState.FREE
        self.pending_peer      : Optional[int] = None
        self.wait_ticks        : int           = 0
        self._agg_since_train  : int           = 0
        self._comm_since_train : int           = 0
        self.n_agg             : int           = 1
        self.finished          : bool          = False

        # D² correcteur de variance
        self._v : Optional[List[torch.Tensor]] = None
        if cfg["aggregation"]["strategy"] == "d2":
            self._v     = [torch.zeros_like(p.data) for p in model.parameters()]
            self._d2_mix = cfg["aggregation"].get("d2_mix_rate", 0.1)

        self._peers  : Dict[int, "Node"] = {}
        self.metrics : List[dict]        = []

    def set_peers(self, peers: Dict[int, "Node"]) -> None:
        self._peers = peers

    # ── Entraînement ──────────────────────────────────────────────────────────

    def train_step(self) -> None:
        self.state = NodeState.FREE
        local_steps = self.cfg["training"].get("local_steps", 1)
        n_epochs    = self.cfg["training"].get("local_epochs", 1)
        n_steps     = self.cfg["training"].get("local_steps", None)

        self.model.train()

        for _epoch in range(n_epochs):
            step = 0
            for X, y in self.loader:
                X, y = X.to(self.device), y.to(self.device)
                if self._v is not None:
                    with torch.no_grad():
                        for p, vi in zip(self.model.parameters(), self._v):
                            p.data.sub_(self._d2_mix * vi)

                params_before = (
                    [p.data.clone() for p in self.model.parameters()]
                    if self._v is not None else None
                )
                self.optim.zero_grad()
                loss = self.criterion(self.model(X), y)
                loss.backward()
                self.optim.step()

                if self._v is not None and params_before is not None:
                    params_after = [p.data.clone() for p in self.model.parameters()]
                    self._v = [
                        (1 - self._d2_mix) * vi + self._d2_mix * (a - b)
                        for vi, a, b in zip(self._v, params_after, params_before)
                    ]
                step += 1
                if n_steps is not None and step >= n_steps:
                    break

        # for _ in range(local_steps):
        #     try:
        #         X, y = next(self._iter)
        #     except StopIteration:
        #         self._iter = iter(self.loader)
        #         X, y = next(self._iter)

        #     X = X.to(self.device, non_blocking=True)
        #     y = y.to(self.device, non_blocking=True)

        #     if self._v is not None:
        #         with torch.no_grad():
        #             for p, vi in zip(self.model.parameters(), self._v):
        #                 p.data.sub_(self._d2_mix * vi)

        #     params_before = (
        #         [p.data.clone() for p in self.model.parameters()]
        #         if self._v is not None else None
        #     )

        #     self.optim.zero_grad()
        #     loss = self.criterion(self.model(X), y)
        #     loss.backward()
        #     nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        #     self.optim.step()

        #     if self._v is not None and params_before is not None:
        #         params_after = [p.data.clone() for p in self.model.parameters()]
        #         self._v = [
        #             (1 - self._d2_mix) * vi + self._d2_mix * (a - b)
        #             for vi, a, b in zip(self._v, params_after, params_before)
        #         ]

        if self.scheduler is not None:
            self.scheduler.step()
        self.round            += 1
        self._agg_since_train  = 0
        self._comm_since_train = 0
        self.n_agg             = 1

    # ── Agrégation centrale ───────────────────────────────────────────────────

    def apply_aggregation(
        self,
        params_self  : List[torch.Tensor],
        params_other : List[torch.Tensor],
        meta_other   : dict,
    ) -> None:
        """
        Applique une agrégation à partir de params pré-capturés.

        params_self  : snapshot des params de self  AVANT agrégation
        params_other : snapshot des params de other AVANT sa propre agrégation
                       (transportés dans le message PARAMS ou REQUEST)
        meta_other   : {round, size, degree, n_agg} de other au moment de l'envoi

        C'est la seule méthode qui modifie self.model.
        """
        agg = self.cfg["aggregation"]
        usw = self.cfg["data"].get("use_size_weight", True)

        new_params = self.agg_fn(
            pa=params_self,
            pb=params_other,
            round_a=self.round,
            round_b=meta_other.get("round", self.round),
            size_a=self.dataset_size if usw else 1,
            size_b=meta_other.get("size", 1) if usw else 1,
            degree_a=len(self.gossip.get_view()),
            degree_b=meta_other.get("degree", 1),
            round_agg_a=self.n_agg,
            round_agg_b=meta_other.get("n_agg", 1),
            staleness_lambda=agg.get("staleness_lambda", 0.9),
            poly_beta=agg.get("poly_beta", 0.5),
            spga_beta=agg.get("spga_beta", 0.5),
            spga_floor=agg.get("spga_floor", 0.5),
            progressive_beta=agg.get("progressive_beta", 0.5),
            progressive_floor=agg.get("progressive_floor", 0.5),
        )

        for p, v in zip(self.model.parameters(), new_params):
            p.data.copy_(v)

        # D² : gossip du correcteur de variance si disponible
        if self._v is not None and meta_other.get("v") is not None:
            usw  = self.cfg["data"].get("use_size_weight", True)
            dA   = float(self.dataset_size if usw else 1)
            dB   = float(meta_other["size"] if usw else 1)
            alpha = (dB / (dA + dB)) / (len(self.gossip.get_view()) + 1)
            v_other = meta_other["v"]
            self._v = [
                vs + alpha * (vo - vs)
                for vs, vo in zip(self._v, v_other)
            ]

        self.n_agg += 1

    def _current_meta(self) -> dict:
        """Métadonnées du nœud au moment de l'appel (pour les messages)."""
        meta = {
            "round" : self.round,
            "size"  : self.dataset_size,
            "degree": len(self.gossip.get_view()),
            "n_agg" : self.n_agg,
        }
        if self._v is not None:
            meta["v"] = [vi.clone() for vi in self._v]
        return meta

    def _current_params(self) -> List[torch.Tensor]:
        """Snapshot des params courants (avant toute agrégation)."""
        return [p.data.clone() for p in self.model.parameters()]

    # ── Communication async (DES) ─────────────────────────────────────────────

    def try_communicate(self) -> Message | None:
        """
        Protocole Hegedűs inline pour le mode DES.

        L'échange est entièrement résolu en un seul appel :
          1. i capture params_i_before et meta_i  (REQUEST)
          2. si j FREE :
               j capture params_j_before et meta_j
               j.apply_aggregation(params_j_before, params_i_before, meta_i)
               j reste FREE
               i.apply_aggregation(params_i_before, params_j_before, meta_j)
             si j WAITING :
               REJECT, rien ne se passe
        """
        self.state = NodeState.FREE  # reset au cas où on serait resté bloqué en WAITING
        if self._comm_since_train >= self.cfg["simulation"]["n_agg_per_round"]:
            return None
        self._comm_since_train += 1
        sim         = self.cfg["simulation"]
        # wait_limit  = sim.get("wait_timeout", 30)
        comm_prob   = sim.get("comm_prob", 0.8)

        # Timeout si on attend depuis trop longtemps
        # if self.state == NodeState.WAITING:
        #     # self.wait_ticks += 1
        #     # if self.wait_ticks >= wait_limit:
        #     #     self.state        = NodeState.FREE
        #     #     self.pending_peer = None
        #     #     self.wait_ticks   = 0
        #     return None

        if self.rng.random() >= comm_prob:

            return None

        view = self.gossip.get_view()
        if not view:
            return None

        peer_id = self.rng.choice(view)
        if peer_id not in self._peers:
            return None
        peer = self._peers[peer_id]

        # ── i envoie REQUEST ──────────────────────────────────────────────────
        params_i_before = self._current_params()
        meta_i          = self._current_meta()

        self.state        = NodeState.WAITING
        self.pending_peer = peer_id

        return Message(
            msgtype=MessageType.REQUEST,
            sender_id=self.node_id,
            receiver_id=peer_id,
            param=params_i_before,
            meta=meta_i,
            arrival_time=0.0,  # à remplir par le simulateur selon la latence
        )

    def receive_message(self, msg: Message) -> Optional[Message]:
        """Traite un message reçu et retourne une réponse si nécessaire."""
        if msg.msgtype == MessageType.REQUEST:
            peer = self._peers.get(msg.sender_id)
            if peer is None:
                return None

            if self.state == NodeState.WAITING:
                # ── j est WAITING → j envoie REJECT ─────────────────────────────
                return Message(
                    msgtype=MessageType.REJECT,
                    sender_id=self.node_id,
                    receiver_id=msg.sender_id,
                    param=[],
                    meta={},
                    arrival_time=0.0,  # à remplir par le simulateur
                )

            # ── j est FREE → j agrège et répond PARAMS(params_j_before) ────
            params_j_before = self._current_params()
            meta_j          = self._current_meta()

            params_i_before = msg.param
            meta_i          = msg.meta

            self.apply_aggregation(params_j_before, params_i_before, meta_i)

            self.state        = NodeState.FREE
            self.pending_peer = None

            return Message(
                msgtype=MessageType.PARAMS,
                sender_id=self.node_id,
                receiver_id=msg.sender_id,
                param=params_j_before,
                meta=meta_j,
                arrival_time=0.0,  # à remplir par le simulateur
            )
        
        elif msg.msgtype == MessageType.PARAMS:
            # i reçoit PARAMS(params_j_before) → agrège, reste FREE
            self.apply_aggregation(self._current_params(), msg.param, msg.meta)
            self.state        = NodeState.FREE
            self.pending_peer = None
            self._agg_since_train += 1
            return None
        
        elif msg.msgtype == MessageType.REJECT:
            # i reçoit REJECT → i passe FREE
            self.state        = NodeState.FREE
            self.pending_peer = None
            self._agg_since_train += 1
            return None

        # if peer.state == NodeState.WAITING:
        #     # ── j envoie REJECT ───────────────────────────────────────────────
        #     return False

        # # ── j est FREE ────────────────────────────────────────────────────────
        # # j capture son état AVANT d'agréger
        # params_j_before = peer._current_params()
        # meta_j          = peer._current_meta()

        # # j reçoit REQUEST → agrège params_i, reste FREE, envoie PARAMS
        # peer.apply_aggregation(params_j_before, params_i_before, meta_i)
        # peer._agg_since_train += 1

        # # i reçoit PARAMS(params_j_before) → agrège, reste FREE
        # self.apply_aggregation(params_i_before, params_j_before, meta_j)
        # self._agg_since_train += 1

        # return True

    # ── Évaluation ────────────────────────────────────────────────────────────

    def evaluate(self) -> Tuple[float, float]:
        self.model.eval()
        with torch.no_grad():
            if self.device.type == "cuda":
                from torch.amp import autocast
                with autocast("cuda"):
                    out = self.model(self._test_X)
            else:
                out = self.model(self._test_X)
            loss = self.criterion(out, self._test_y).item()
            acc  = (out.argmax(1) == self._test_y).float().mean().item()
        return acc, loss

    def record_metrics(self) -> None:
        acc, loss = self.evaluate()
        self.metrics.append({
            "round"   : self.round,
            "accuracy": acc,
            "loss"    : loss,
        })

    @property
    def ready_to_train(self) -> bool:
        return self._comm_since_train >= self.cfg["simulation"]["n_agg_per_round"]
