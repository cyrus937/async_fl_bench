from __future__ import annotations

from typing import Optional, Tuple

import torch.nn as nn
import torch.optim as optim


def _to_float(v, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _to_int(v, default: int) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _to_bool(v, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        vv = v.strip().lower()
        if vv in {"1", "true", "yes", "on"}:
            return True
        if vv in {"0", "false", "no", "off"}:
            return False
    return default


def _is_auto(v) -> bool:
    return isinstance(v, str) and v.strip().lower() == "auto"


def _default_lr(dataset_name: str, optimizer_name: str) -> float:
    if optimizer_name in {"adam", "adamw"}:
        if dataset_name in {"cifar10", "cifar100"}:
            return 1e-3
        if dataset_name == "celeba":
            return 2e-3
        return 1e-3

    # SGD
    if dataset_name in {"cifar10", "cifar100"}:
        return 5e-2
    if dataset_name in {"mnist", "femnist"}:
        return 1e-2
    return 1e-2


def _default_weight_decay(dataset_name: str, optimizer_name: str) -> float:
    if optimizer_name == "adamw":
        return 1e-2 if dataset_name == "celeba" else 1e-4
    if dataset_name in {"cifar10", "cifar100"}:
        return 5e-4
    return 1e-4


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: dict,
) -> Tuple[optim.Optimizer, Optional[optim.lr_scheduler.LRScheduler]]:
    tr = cfg.get("training", {})
    data_name = str(cfg.get("data", {}).get("name", "")).lower()

    optimizer_name = str(tr.get("optimizer", "auto")).lower()
    if optimizer_name == "auto":
        optimizer_name = "adamw" if data_name == "celeba" else "sgd"

    lr_raw = tr.get("lr", "auto")
    lr_default = _default_lr(data_name, optimizer_name)
    if lr_raw is None or _is_auto(lr_raw):
        lr = lr_default
    else:
        lr = _to_float(lr_raw, lr_default)

    wd = _to_float(tr.get("weight_decay", _default_weight_decay(data_name, optimizer_name)),
                   _default_weight_decay(data_name, optimizer_name))

    if optimizer_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=_to_float(tr.get("momentum", 0.9), 0.9),
            # weight_decay=wd,
            # nesterov=_to_bool(tr.get("nesterov", True), True),
        )
    elif optimizer_name == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=wd,
        )
    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=wd,
        )
    else:
        raise ValueError(
            f"training.optimizer inconnu: '{optimizer_name}'. "
            "Valeurs: auto | sgd | adam | adamw"
        )

    scheduler_name = str(tr.get("scheduler", "auto")).lower()
    if scheduler_name == "auto":
        scheduler_name = "cosine"

    if scheduler_name in {"none", "off", "false", "no"}:
        scheduler = None
    elif scheduler_name == "cosine":
        t_max = _to_int(tr.get("scheduler_t_max", cfg.get("simulation", {}).get("n_rounds", 1)), 1)
        t_max = max(1, t_max)
        eta_min = _to_float(tr.get("eta_min", lr * 0.01), lr * 0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=eta_min,
        )
    elif scheduler_name == "step":
        step_size = max(1, _to_int(tr.get("step_size", 50), 50))
        gamma = _to_float(tr.get("gamma", 0.1), 0.1)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
        )
    else:
        raise ValueError(
            f"training.scheduler inconnu: '{scheduler_name}'. "
            "Valeurs: auto | cosine | step | none"
        )

    return optimizer, scheduler
