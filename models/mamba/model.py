"""
Simplified SSM / Mamba-style model for architecture comparison.

For production use, replace SimplifiedSSMBlock with the real
mamba_ssm.modules.mamba_simple.Mamba block:

    from mamba_ssm.modules.mamba_simple import Mamba

    self.mixer = Mamba(d_model=d_model, d_state=d_state, ...)
"""
import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig

from models import register_model
from models.base import BaseModel


class SimplifiedSSMBlock(nn.Module):
    """
    A minimal linear recurrence that approximates SSM behavior.
    Replace with real Mamba kernel for production benchmarks.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        xz = self.in_proj(x)
        xz = rearrange(xz, "b t d -> b d t")
        x_part, z = xz.chunk(2, dim=1)

        x_conv = self.conv1d(x_part)[..., :T]
        x_conv = F.silu(x_conv)
        x_conv = rearrange(x_conv, "b d t -> b t d")

        x_dbl = self.x_proj(x_conv)
        dt, B_proj, C_proj = torch.split(
            x_dbl, [self.d_inner, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))

        # Simplified: use cumsum as a proxy for recurrence (not exact Mamba)
        y = x_conv * dt
        y = y.cumsum(dim=1) * 0.1 + x_conv * self.D.unsqueeze(0).unsqueeze(0)

        z = rearrange(z, "b d t -> b t d")
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = SimplifiedSSMBlock(d_model, d_state, d_conv, expand)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mixer(self.norm(x)))


@register_model("mamba")
class MambaLM(BaseModel):
    """SSM / Mamba-style causal language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        max_seq_len: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [MambaBlock(d_model, d_state, d_conv, expand, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.embed.weight = self.head.weight
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "MambaLM":
        return cls(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            d_state=cfg.get("d_state", 16),
            d_conv=cfg.get("d_conv", 4),
            expand=cfg.get("expand", 2),
            max_seq_len=cfg.get("max_seq_len", 2048),
            dropout=cfg.get("dropout", 0.1),
        )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        labels = batch.get("labels", input_ids)

        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        return {"loss": loss, "logits": logits}

    def compute_metrics(
        self, batch: Dict[str, Any], outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        loss = outputs["loss"].item()
        return {"val_loss": loss, "val_ppl": math.exp(min(loss, 20))}
