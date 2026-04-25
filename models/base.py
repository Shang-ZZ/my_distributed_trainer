from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig


class BaseModel(nn.Module, ABC):
    """
    All models must subclass this and register via @register_model.
    forward() receives a batch dict and returns a dict with at minimum 'loss'.
    """

    @classmethod
    @abstractmethod
    def from_config(cls, cfg: DictConfig) -> "BaseModel":
        """Construct model from Hydra DictConfig."""
        ...

    @abstractmethod
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Args:
            batch: dict from DataModule.collate_fn — keys are model-specific.
        Returns:
            dict with required key 'loss' (scalar tensor) and optional 'logits'.
        """
        ...

    def get_param_groups(self) -> List[Dict]:
        """Override to implement layer-wise or weight-decay-filtered param groups."""
        return [{"params": self.parameters()}]

    def compute_metrics(
        self, batch: Dict[str, Any], outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Override to add model-specific eval metrics (e.g. perplexity, BLEU)."""
        return {}

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        total = self.num_parameters(trainable_only=False)
        trainable = self.num_parameters(trainable_only=True)
        return (
            f"{self.__class__.__name__}("
            f"total_params={total:,}, trainable={trainable:,})"
        )
