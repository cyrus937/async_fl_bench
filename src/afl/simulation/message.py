from dataclasses import dataclass
from enum import Enum
from typing import List

import torch

class MessageType(Enum):
    REQUEST = "REQUEST"
    PARAMS = "PARAMS"
    REJECT = "REJECT"

@dataclass
class Message:
    """
    Message pour la simulation par événements discrets (DES).

    Un message représente une communication entre nœuds, avec un délai
    de transmission modélisé par `arrival_time`. Les messages sont
    triés dans le tas (heapq) par `arrival_time` pour simuler l'asynchronisme.

    Attributs :
      sender_id: ID du nœud émetteur
      receiver_id: ID du nœud destinataire
      param: Liste des tenseurs de paramètres (ex. modèle)
      meta: Métadonnées associées au message (ex. round, size, degree, n_agg)
      arrival_time: Temps de réception prévu (temps de simulation)
    """
    msgtype: MessageType
    sender_id: int
    receiver_id: int
    param: List[torch.Tensor]
    meta: dict  # Contenu générique, peut être adapté selon les besoins
    arrival_time: float

    def __repr__(self) -> str:
        return (f"Message(from={self.sender_id}, to={self.receiver_id}, "
                f"arrival={self.arrival_time:.4f})")