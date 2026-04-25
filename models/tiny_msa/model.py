"""
TinyMSA_DDTree_MT wrapper — integrates into the distributed training framework.

Architecture:
  src_embed → TinyMSA Encoder → DocFusion → FastDecoder → output_proj

Key adaptations:
  - forward(batch) accepts batch dict and returns {"loss": ..., "logits": ...}
  - set_epoch(epoch, total) updates teacher-forcing ratio (sqrt decay)
  - generate_translations() runs beam search for BLEU evaluation
  - get_param_groups() applies weight decay only to non-bias/norm params
"""
import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from models import register_model
from models.base import BaseModel
from models.tiny_msa.loader import load_tinymsa_model_class


@register_model("tiny_msa")
class TinyMSAMT(BaseModel):
    """
    Wrapper around TinyMSA_DDTree_MT's Model class.

    batch keys expected:
        src  : [B, S]    — source token ids
        tgt  : [B, T]    — target token ids (includes SOS and EOS)
        docs : [B, N, L] — document token ids
    """

    def __init__(
        self,
        raw_config: dict,
        vocab_size: int,
        tgt_tokenizer=None,
        tf_start: float = 0.9,
        tf_end: float = 0.3,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        _TinyMSAModel = load_tinymsa_model_class()
        self._model = _TinyMSAModel(raw_config, vocab_size)

        self.tgt_tokenizer   = tgt_tokenizer
        self.tf_start        = tf_start
        self.tf_end          = tf_end
        self.label_smoothing = label_smoothing
        self._current_epoch  = 0
        self._total_epochs   = 100
        self._pad_id         = 0  # overridden by DataModule via set_pad_id()

    # ------------------------------------------------------------------
    # Framework interface
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: DictConfig) -> "TinyMSAMT":
        raw_config = {
            "model": {
                "d_model":     cfg.d_model,
                "n_heads":     cfg.n_heads,
                "d_ff":        cfg.get("d_ff", cfg.d_model * 4),
                "n_layers":    cfg.n_layers,
                "dropout":     cfg.get("dropout", 0.1),
                "max_seq_len": cfg.max_seq_len,
            }
        }
        return cls(
            raw_config=raw_config,
            vocab_size=cfg.tgt_vocab_size,
            tf_start=cfg.get("tf_start", 0.9),
            tf_end=cfg.get("tf_end", 0.3),
            label_smoothing=cfg.get("label_smoothing", 0.1),
        )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        src  = batch["src"]    # [B, S]
        tgt  = batch["tgt"]    # [B, T]  includes SOS + EOS
        docs = batch["docs"]   # [B, N, L]

        # Teacher forcing: input = tgt[:-1], labels = tgt[1:]
        tgt_input  = tgt[:, :-1]   # [B, T-1]  drop last (EOS)
        tgt_labels = tgt[:, 1:]    # [B, T-1]  drop first (SOS)

        logits = self._model(
            src, tgt_input, docs,
            teacher_forcing_ratio=self._tf_ratio(),
        )   # [B, T-1, V]

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt_labels.reshape(-1),
            ignore_index=self._pad_id,
            label_smoothing=self.label_smoothing,
        )
        return {"loss": loss, "logits": logits}

    def compute_metrics(
        self, batch: Dict[str, Any], outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        loss = outputs["loss"].item()
        return {"val_loss": loss, "val_ppl": math.exp(min(loss, 20))}

    def get_param_groups(self) -> List[Dict]:
        decay, no_decay = [], []
        exclude = ("bias", "norm", "embed")
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(ex in name for ex in exclude):
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay,    "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    # ------------------------------------------------------------------
    # Epoch-level hooks
    # ------------------------------------------------------------------

    def set_epoch(self, epoch: int, total_epochs: int) -> None:
        """Called by trainer before each epoch — updates teacher-forcing ratio."""
        self._current_epoch = epoch
        self._total_epochs  = total_epochs

    def set_pad_id(self, pad_id: int) -> None:
        self._pad_id = pad_id

    # ------------------------------------------------------------------
    # BLEU evaluation (used by BLEUCallback)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_translations(
        self,
        val_loader,
        max_len: int = 64,
        beam_width: int = 5,
        device: Optional[torch.device] = None,
    ) -> float:
        """
        Run beam search on the full validation set and compute corpus BLEU.
        Requires sacrebleu: pip install sacrebleu
        """
        try:
            from sacrebleu.metrics import BLEU
        except ImportError:
            raise ImportError("sacrebleu is required for BLEU evaluation: pip install sacrebleu")

        if self.tgt_tokenizer is None:
            raise RuntimeError(
                "tgt_tokenizer not set on TinyMSAMT. "
                "Call model.tgt_tokenizer = tokenizer after building the model."
            )

        self.eval()
        all_hyps: List[str] = []
        all_refs: List[str] = []
        bleu_metric = BLEU(tokenize="none")

        for batch in val_loader:
            src  = batch["src"].to(device)
            docs = batch["docs"].to(device)
            tgt  = batch["tgt"]  # stay on CPU for decoding

            gen_ids = self._model.generate(
                src, docs,
                max_len=max_len,
                beam_width=beam_width,
                sos_id=self.tgt_tokenizer.sos_token_id,
                eos_id=self.tgt_tokenizer.eos_token_id,
                pad_id=self.tgt_tokenizer.pad_token_id,
            )  # [B, T_out]

            for i in range(src.size(0)):
                hyp = self.tgt_tokenizer.decode(gen_ids[i].cpu().tolist())
                ref = self.tgt_tokenizer.decode(tgt[i].tolist())
                all_hyps.append(hyp)
                all_refs.append(ref)

        result = bleu_metric.corpus_score(all_hyps, [all_refs])
        return result.score

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _tf_ratio(self) -> float:
        """Square-root teacher-forcing decay (matches original training script)."""
        progress = self._current_epoch / max(self._total_epochs, 1)
        return max(self.tf_end, self.tf_start - (self.tf_start - self.tf_end) * progress ** 0.5)
