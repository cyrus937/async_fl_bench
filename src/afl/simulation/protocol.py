"""
Types de messages du protocole Hegedűs.
Partagés entre le simulateur async (DES) et le simulateur synchrone (queue).

Protocole :
  REQUEST(i → j, params_i_before) :
    · params_i_before = snapshot des params de i au moment où il envoie
    · j est FREE  → j agrège params_i, j reste FREE, j envoie PARAMS
    · j est WAITING → j envoie REJECT

  PARAMS(j → i, params_j_before) :
    · params_j_before = snapshot des params de j AVANT qu'il agrège
    · i agrège params_j_before, i passe FREE

  REJECT(j → i) :
    · i passe FREE, aucune agrégation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional

import torch


class MsgType(Enum):
    REQUEST = auto()
    PARAMS  = auto()
    REJECT  = auto()


@dataclass
class Message:
    """
    Message du protocole Hegedűs.

    params     : snapshot des paramètres de l'émetteur AVANT toute agrégation
    meta       : métadonnées de l'émetteur au moment de l'envoi
                 (round, dataset_size, degree, n_agg)
    """
    type      : MsgType
    sender_id : int
    target_id : int
    params    : Optional[List[torch.Tensor]] = None
    meta      : Dict                         = field(default_factory=dict)
