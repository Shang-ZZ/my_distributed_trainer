import heapq
import os
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from callbacks.base import Callback

if TYPE_CHECKING:
    from trainers.distributed_trainer import DistributedTrainer


class CheckpointCallback(Callback):
    """
    Save best and latest checkpoints based on a monitored metric.

    Phase 4 improvements:
      - save_top_k: maintains a min/max heap of top-K checkpoints and
        automatically removes the worst one when the budget is exceeded.
      - Full training state (optimizer + scheduler) is saved via trainer.save_checkpoint().
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        save_top_k: int = 3,
        save_last: bool = True,
        dirpath: Optional[str] = None,
    ):
        assert mode in ("min", "max")
        self.monitor = monitor
        self.mode    = mode
        self.save_top_k = save_top_k
        self.save_last  = save_last
        self.dirpath    = dirpath

        # Heap of (priority, path) pairs.
        # For mode="min": priority = metric value  (pop worst = largest)
        # For mode="max": priority = -metric value (pop worst = most negative)
        self._heap: List[Tuple[float, str]] = []

    def on_train_start(self, trainer: "DistributedTrainer") -> None:
        if self.dirpath is None:
            self.dirpath = os.path.join(trainer.cfg.output_dir, "checkpoints")
        os.makedirs(self.dirpath, exist_ok=True)

    def on_epoch_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        if not trainer.accelerator.is_main_process:
            return

        if self.save_last:
            trainer.save_checkpoint(
                os.path.join(self.dirpath, "last.pt"), epoch, metrics
            )

        if self.monitor not in metrics:
            return

        current  = metrics[self.monitor]
        priority = current if self.mode == "min" else -current
        path     = os.path.join(self.dirpath, f"epoch{epoch:04d}_{self.monitor}={current:.4f}.pt")

        # Decide if this checkpoint beats what we have
        if len(self._heap) < self.save_top_k or self._is_better(priority):
            trainer.save_checkpoint(path, epoch, metrics)
            heapq.heappush(self._heap, (-priority, path))  # max-heap on "goodness"

            trainer.accelerator.print(
                f"[Checkpoint] Saved (top-{self.save_top_k}) "
                f"{self.monitor}={current:.4f} → {os.path.basename(path)}"
            )

            # Evict the worst checkpoint when over budget
            while len(self._heap) > self.save_top_k:
                _, evict_path = heapq.heappop(self._heap)
                if os.path.exists(evict_path):
                    os.remove(evict_path)
                    trainer.accelerator.print(
                        f"[Checkpoint] Evicted {os.path.basename(evict_path)}"
                    )

    def _is_better(self, new_priority: float) -> bool:
        """True if new_priority is better than the worst checkpoint in the heap."""
        if not self._heap:
            return True
        worst_priority = -self._heap[0][0]  # negate back to "goodness"
        return new_priority > worst_priority

    @property
    def best_path(self) -> Optional[str]:
        """Path of the current best checkpoint (None if empty)."""
        if not self._heap:
            return None
        # Best = highest priority in the heap = last element after sort
        return max(self._heap, key=lambda x: x[0])[1]
