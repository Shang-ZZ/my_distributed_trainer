"""
BLEUCallback — epoch-level BLEU evaluation via beam search.

Runs generate_translations() on the model (must be implemented),
logs corpus BLEU to the tracker, and adds it to the epoch metrics dict
so CheckpointCallback can monitor it.

Usage in train.py:
    callbacks = [
        ...,
        BLEUCallback(eval_every=5, beam_width=5),
    ]
"""
from typing import TYPE_CHECKING, Dict

from callbacks.base import Callback

if TYPE_CHECKING:
    from trainers.distributed_trainer import DistributedTrainer


class BLEUCallback(Callback):
    """
    Compute corpus BLEU every `eval_every` epochs using beam search.

    The model must expose:
        generate_translations(val_loader, max_len, beam_width, device) -> float
    """

    def __init__(
        self,
        eval_every: int = 5,
        beam_width: int = 5,
        max_gen_len: int = 64,
        monitor_key: str = "val_bleu",
    ):
        self.eval_every  = eval_every
        self.beam_width  = beam_width
        self.max_gen_len = max_gen_len
        self.monitor_key = monitor_key

    def on_epoch_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        # Only on main process, only every eval_every epochs
        if not trainer.accelerator.is_main_process:
            return
        if (epoch + 1) % self.eval_every != 0:
            return
        if trainer.val_loader is None:
            return

        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        if not hasattr(unwrapped, "generate_translations"):
            trainer.accelerator.print(
                "[BLEUCallback] Model has no generate_translations() — skipping BLEU."
            )
            return

        trainer.accelerator.print(
            f"[BLEUCallback] Running BLEU eval (beam={self.beam_width}) ..."
        )
        bleu = unwrapped.generate_translations(
            val_loader=trainer.val_loader,
            max_len=self.max_gen_len,
            beam_width=self.beam_width,
            device=trainer.accelerator.device,
        )

        metrics[self.monitor_key] = bleu
        trainer.accelerator.log({self.monitor_key: bleu}, step=epoch)
        trainer.accelerator.print(
            f"[BLEUCallback] Epoch {epoch + 1}: {self.monitor_key}={bleu:.2f}"
        )
