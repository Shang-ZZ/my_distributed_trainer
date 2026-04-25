from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset


class BaseDataModule(ABC):
    """
    Encapsulates dataset construction, splitting, and DataLoader creation.
    Subclass and register via @register_dataset.
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    @abstractmethod
    def setup(self) -> None:
        """Download / tokenize / build datasets. Called once before training."""
        ...

    @abstractmethod
    def train_dataset(self) -> Dataset:
        ...

    @abstractmethod
    def val_dataset(self) -> Dataset:
        ...

    def collate_fn(self, batch: List[Any]) -> Dict[str, torch.Tensor]:
        """Override if you need custom batching logic."""
        return torch.utils.data.default_collate(batch)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset(),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.get("num_workers", 4),
            pin_memory=self.cfg.get("pin_memory", True),
            collate_fn=self.collate_fn,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset(),
            batch_size=self.cfg.get("eval_batch_size", self.cfg.batch_size),
            shuffle=False,
            num_workers=self.cfg.get("num_workers", 4),
            pin_memory=self.cfg.get("pin_memory", True),
            collate_fn=self.collate_fn,
        )
