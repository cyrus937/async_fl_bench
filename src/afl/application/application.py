import base64
import pickle
import random
from time import time
from typing import Callable, List, Optional, Tuple

from nodemanager.application import App
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from afl.simulation.node import NodeState
from afl.simulation.optim_utils import build_optimizer_and_scheduler
from afl.simulation.protocol import Message, MsgType


class Application(App):
    def __init__(
        self,
        node_id: int,
        model: nn.Module,
        loader: DataLoader,
        test_data: Tuple[torch.Tensor, torch.Tensor],
        dataset_size: int,
        agg_fn: Callable,
        cfg: dict,
        speed: float,
        rng: random.Random,
        id: str = None,
    ):
        application = cfg["application"]
        super().__init__(
            name=application.get("name", "async_fl_bench"),
            cycles=(
                (cfg["simulation"]["n_rounds"] * cfg["simulation"]["n_agg_per_round"])
                + 1
                if cfg["simulation"]["n_rounds"] > 0
                else -1
            ),
            elapsed_time=application.get("elapsed_time", 2.0),
            id=id,
        )
        self.node_id = node_id
        self.model = model
        self.loader = loader
        self.dataset_size = dataset_size
        self.agg_fn = agg_fn
        self.cfg = cfg
        self.speed = speed
        self.rng = rng
        self.device = next(model.parameters()).device

        self._test_X, self._test_y = test_data
        self._iter = iter(loader)

        self.optim, self.scheduler = build_optimizer_and_scheduler(model, cfg)
        self.criterion = nn.CrossEntropyLoss()

        # État protocole Hegedűs
        self.round: int = 0
        self.state: str = NodeState.FREE
        self.pending_peer: Optional[int] = None
        self.wait_ticks: int = 0
        self._agg_since_train: int = 0
        self.n_agg: int = 1

        # D² correcteur de variance
        self._v: Optional[List[torch.Tensor]] = None
        if cfg["aggregation"]["strategy"] == "d2":
            self._v = [torch.zeros_like(p.data) for p in model.parameters()]
            self._d2_mix = cfg["aggregation"].get("d2_mix_rate", 0.1)

        # self._peers  : Dict[int, "Node"] = {}
        self.metrics: List[dict] = []
        self.count_steps: int = 0
        self.degree: int = 4

        self.node_name: Optional[str] = f"Node_{node_id}"

    def _serialize_message(self, msg: Message) -> str:
        return base64.b64encode(pickle.dumps(msg)).decode("utf-8")

    def _deserialize_message(self, payload: str) -> Message:
        decoded = base64.b64decode(payload.encode("utf-8"))
        msg = pickle.loads(decoded)
        if not isinstance(msg, Message):
            raise TypeError(f"Decoded payload is not Message: {type(msg)}")
        return msg

    def handle_message(self, message: str, node_id: str = None):
        msg = self._deserialize_message(message)
        if msg:
            response = self.receive_message(msg)
            if response:
                self.send_message(
                    message=self._serialize_message(response),
                    destination=response.target_id,
                )
        return super().handle_message(message, node_id)

    def periodic_run(self, view: List[str], node_id: str = None):
        if view:
            self.degree = len(view)

        if self.node_name is None:
            self.node_name = self.id

        round_num = self.count_steps // self.cfg["simulation"]["n_agg_per_round"]
        step_in_round = self.count_steps % self.cfg["simulation"]["n_agg_per_round"]

        if step_in_round == 0:
            if round_num > 1:
                self.record_metrics()

            if round_num > self.cfg["simulation"]["n_rounds"]:
                return

            try:
                # start_time = time.time()
                self.train_step()
                # end_time = time.time()
            except Exception as e:
                print(f"Error during training step: {e}")
        else:
            try:
                msg = self.try_communicate(view)
                if msg:
                    self.send_message(
                        message=self._serialize_message(msg),
                        destination=msg.target_id,
                    )
            except Exception as e:
                print(f"Error during communication step: {e}")
        self.count_steps += 1

        # return super().periodic_run(view, node_id)

    def train_step(self) -> None:
        print(f"\n  [Node {self.node_id}] Starting training step for round {self.round + 1}")
        n_epochs = self.cfg["training"].get("local_epochs", 1)
        n_steps = self.cfg["training"].get("local_steps", None)

        self.model.train()

        for _ in range(n_epochs):
            step = 0
            for X, y in self.loader:
                X, y = X.to(self.device), y.to(self.device)
                if self._v is not None:
                    with torch.no_grad():
                        for p, vi in zip(self.model.parameters(), self._v):
                            p.data.sub_(self._d2_mix * vi)

                params_before = (
                    [p.data.clone() for p in self.model.parameters()]
                    if self._v is not None
                    else None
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
        if self.scheduler is not None:
            self.scheduler.step()
        self.round += 1
        self._agg_since_train = 0
        self.n_agg = 0
        print(f"  [Node {self.node_id}] Finished training step for round {self.round} "
              f"(agg_since_train reset to 0)")

    def try_communicate(self, view: List[str]) -> Message | None:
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
        sim = self.cfg["simulation"]
        # wait_limit  = sim.get("wait_timeout", 30)
        comm_prob = sim.get("comm_prob", 0.8)

        if self.state == NodeState.WAITING:
            return None

        if self.rng.random() >= comm_prob:
            return None

        if not view:
            return None

        peer_id = self.rng.choice(view)

        # ── i envoie REQUEST ──────────────────────────────────────────────────
        params_i_before = self._current_params()
        meta_i = self._current_meta()

        self.state = NodeState.WAITING
        self.pending_peer = peer_id

        return Message(
            type=MsgType.REQUEST,
            sender_id=self.node_id,
            target_id=peer_id,
            params=params_i_before,
            meta=meta_i,
        )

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
            acc = (out.argmax(1) == self._test_y).float().mean().item()
        return acc, loss

    def record_metrics(self) -> None:
        acc, loss = self.evaluate()
        self.metrics.append(
            {
                "round": self.round,
                "accuracy": acc,
                "loss": loss,
            }
        )

    def apply_aggregation(
        self,
        params_self: List[torch.Tensor],
        params_other: List[torch.Tensor],
        meta_other: dict,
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
            degree_a=self.degree,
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
            usw = self.cfg["data"].get("use_size_weight", True)
            dA = float(self.dataset_size if usw else 1)
            dB = float(meta_other["size"] if usw else 1)
            alpha = (dB / (dA + dB)) / (self.degree + 1)
            v_other = meta_other["v"]
            self._v = [vs + alpha * (vo - vs) for vs, vo in zip(self._v, v_other)]

        self.n_agg += 1

    def receive_message(self, msg: Message) -> Optional[Message]:
        """Traite un message reçu et retourne une réponse si nécessaire."""
        if msg.type == MsgType.REQUEST:

            if self.state == NodeState.WAITING:
                # ── j est WAITING → j envoie REJECT ─────────────────────────────
                return Message(
                    type=MsgType.REJECT,
                    sender_id=self.node_id,
                    target_id=msg.sender_id,
                    params=[],
                    meta={},
                )

            # ── j est FREE → j agrège et répond PARAMS(params_j_before) ────
            params_j_before = self._current_params()
            meta_j = self._current_meta()

            params_i_before = msg.params
            meta_i = msg.meta

            self.apply_aggregation(params_j_before, params_i_before, meta_i)

            self.state = NodeState.FREE
            self.pending_peer = None

            return Message(
                type=MsgType.PARAMS,
                sender_id=self.node_id,
                target_id=msg.sender_id,
                params=params_j_before,
                meta=meta_j,
            )

        elif msg.type == MsgType.PARAMS:
            # i reçoit PARAMS(params_j_before) → agrège, reste FREE
            self.apply_aggregation(self._current_params(), msg.params, msg.meta)
            self.state = NodeState.FREE
            self.pending_peer = None
            self._agg_since_train += 1
            return None

        elif msg.type == MsgType.REJECT:
            # i reçoit REJECT → i passe FREE
            self.state = NodeState.FREE
            self.pending_peer = None
            self._agg_since_train += 1
            return None

    def _current_meta(self) -> dict:
        """Métadonnées du nœud au moment de l'appel (pour les messages)."""
        meta = {
            "round": self.round,
            "size": self.dataset_size,
            "degree": self.degree,
            "n_agg": self.n_agg,
        }
        if self._v is not None:
            meta["v"] = [vi.clone() for vi in self._v]
        return meta

    def _current_params(self) -> List[torch.Tensor]:
        """Snapshot des params courants (avant toute agrégation)."""
        return [p.data.clone() for p in self.model.parameters()]
    
    def _print_progress(self) -> None:
        n_rounds = self.cfg["simulation"]["n_rounds"]
        step = max(1, n_rounds // 10)
        # step = 1
        if self.round % step == 0 or self.round == n_rounds:
            m = self.metrics[-1] if self.metrics else {}
            print(
                f"  node={self.node_id:2d}"
                f"  round={self.round:4d}/{n_rounds}"
                f"  acc={m.get('accuracy', 0):.3f}"
                f"  loss={m.get('loss', 0):.4f}"
                # f"  speed={self.speed:.1f}x"
            )
