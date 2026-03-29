"""Training utilities: seeding, logging, and checkpoint management."""
import os
import random
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(
    log_dir: str = "./logs",
    log_level: str = "INFO",
    log_filename: str = "training.log"
) -> logging.Logger:
    """Configure dual file + stdout logging."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("lowlight_unet")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, log_filename), encoding="utf-8"
    )
    file_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


class CheckpointManager:
    """Saves and loads training checkpoints with automatic cleanup."""

    def __init__(self, save_dir: str = "./checkpoints", keep_last_k: int = 3) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = keep_last_k
        self._saved_checkpoints: list = []

    def save(
        self,
        model: nn.Module,
        epoch: int,
        metrics: Dict[str, Any],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        is_best: bool = False
    ) -> str:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "metrics": metrics,
        }

        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        torch.save(checkpoint, checkpoint_path)
        self._saved_checkpoints.append(checkpoint_path)

        if is_best:
            best_path = self.save_dir / "best_model.pt"
            torch.save(checkpoint, best_path)

        self._cleanup()
        return str(checkpoint_path)

    def load(
        self,
        checkpoint_path: str,
        model: nn.Module,
        device: str = "cuda:0",
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None
    ) -> Dict[str, Any]:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        return {
            "epoch": checkpoint["epoch"],
            "metrics": checkpoint.get("metrics", {}),
        }

    def _cleanup(self) -> None:
        if self.keep_last_k <= 0:
            return
        while len(self._saved_checkpoints) > self.keep_last_k:
            old_path = self._saved_checkpoints.pop(0)
            if old_path.exists() and old_path.name != "best_model.pt":
                old_path.unlink()

    def get_latest_checkpoint(self) -> Optional[str]:
        checkpoints = sorted(self.save_dir.glob("checkpoint_epoch_*.pt"))
        if checkpoints:
            return str(checkpoints[-1])
        return None
