"""
Gossip Sampler — Peer Sampling Service (Jelasity et al. ACM TOCS 2007).

Tourne dans un thread background indépendant du simulateur principal.
La vue est mise à jour en wall-clock time réel, ce qui garantit un
comportement véritablement asynchrone par rapport à la simulation DES.
"""
from __future__ import annotations

import random
import threading
import time
from typing import List


class GossipSampler:
    """
    Maintient une vue partielle dynamique du réseau.

    Thread background : toutes les `interval` secondes (wall-clock),
    remplace aléatoirement un pair de la vue par un pair inconnu.

    Ref : Jelasity, M., Voulgaris, S., Guerraoui, R., Kermarrec, A.-M.,
          & Van Steen, M. (2007). Gossip-based peer sampling.
          ACM TOCS 25(3). doi:10.1145/1275517.1275520
    """

    def __init__(
        self,
        node_id: int,
        all_ids: List[int],
        view_size: int,
        interval: float,
        rng: random.Random | None = None,
    ):
        self._id = node_id
        self._all = [i for i in all_ids if i != node_id]
        self._size = view_size
        self._interval = interval
        self._rng = rng or random.Random()

        # Vue initiale aléatoire
        k = min(view_size, len(self._all))
        self._view: List[int] = self._rng.sample(self._all, k)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ── API publique ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Démarre le thread background."""
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name=f"gossip-{self._id}",
        )
        self._thread.start()

    def stop(self) -> None:
        """Arrête le thread background."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def get_view(self) -> List[int]:
        """Retourne une copie de la vue courante (thread-safe)."""
        with self._lock:
            return list(self._view)

    def set_all_ids(self, all_ids: List[int]) -> None:
        """Met à jour la liste complète des pairs (sans self)."""
        with self._lock:
            self._all = [i for i in all_ids if i != self._id]

    # ── Loop interne ─────────────────────────────────────────────────────────

    def _loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(self._interval)
            self._update()

    def _update(self) -> None:
        """Remplace un pair aléatoire de la vue par un inconnu."""
        with self._lock:
            if not self._all:
                return
            candidate = self._rng.choice(self._all)
            if candidate not in self._view:
                if len(self._view) >= self._size:
                    idx = self._rng.randrange(len(self._view))
                    self._view.pop(idx)
                self._view.append(candidate)
