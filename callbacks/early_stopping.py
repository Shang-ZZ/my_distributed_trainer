from typing import TYPE_CHECKING, Dict

from callbacks.base import Callback

if TYPE_CHECKING:
    from trainers.distributed_trainer import DistributedTrainer


class EarlyStoppingCallback(Callback):
    """Stop training when monitored metric stops improving."""

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        mode: str = "min",
        min_delta: float = 1e-4,
    ):
        assert mode in ("min", "max")
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self._best_value = float("inf") if mode == "min" else float("-inf")
        self._wait = 0
        self._stop = False

    def on_epoch_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        if self.monitor not in metrics:
            return

        current = metrics[self.monitor]
        improved = (
            current < self._best_value - self.min_delta
            if self.mode == "min"
            else current > self._best_value + self.min_delta
        )
        if improved:
            self._best_value = current
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                trainer.accelerator.print(
                    f"[EarlyStopping] No improvement in {self.monitor} "
                    f"for {self.patience} epochs. Stopping."
                )
                self._stop = True

    def should_stop(self) -> bool:
        return self._stop
