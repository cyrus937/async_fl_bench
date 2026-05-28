"""
Événements pour la simulation par événements discrets (DES).

Le simulateur maintient un tas (heapq) d'événements triés par temps.
Chaque événement est traité séquentiellement dans l'ordre chronologique,
ce qui donne un comportement déterministe et reproductible tout en
modélisant l'asynchronisme via les temps planifiés.

Architecture :
  t=0.0  TRAIN(node=3)
  t=0.2  COMM(node=1)
  t=0.2  TRAIN(node=7)
  t=0.4  COMM(node=3)
  ...

Le "temps" est une unité abstraite de simulation (pas du wall-clock).
La vitesse hétérogène de chaque nœud est modélisée par l'intervalle
entre deux événements consécutifs : nœud rapide → petit intervalle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from afl.simulation.message import Message


class EventType(Enum):
    TRAIN = auto()      # Descente de gradient locale
    COMMUNICATE = auto()  # Tentative d'échange avec un voisin
    AGGREGATE = auto()   # Agrégation de modèles reçus (optionnel, selon la stratégie)


@dataclass(order=True)
class Event:
    """
    Événement DES.

    `order=True` permet le tri par (time, node_id) dans le heapq,
    ce qui assure un ordre déterministe en cas d'égalité de temps.
    """
    time: float
    node_id: int
    etype: EventType = field(compare=False)
    message: Message | None = field(default=None, compare=False)

    def __repr__(self) -> str:
        if self.message:
            return (f"Event(time={self.time:.4f}, node={self.node_id}, "
                    f"type={self.etype.name}, msg={self.message})")
        else:
            return (f"Event(time={self.time:.4f}, node={self.node_id}, "
                    f"type={self.etype.name})")
