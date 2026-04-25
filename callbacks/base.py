from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from trainers.distributed_trainer import DistributedTrainer


class Callback:
    """Base hook class. Override only the hooks you need."""

    def on_train_start(self, trainer: "DistributedTrainer") -> None:
        pass

    def on_train_end(self, trainer: "DistributedTrainer") -> None:
        pass

    def on_epoch_start(self, trainer: "DistributedTrainer", epoch: int) -> None:
        pass

    def on_epoch_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        pass

    def on_step_end(
        self,
        trainer: "DistributedTrainer",
        global_step: int,
        loss: float,
    ) -> None:
        pass

    def on_eval_start(self, trainer: "DistributedTrainer", epoch: int) -> None:
        pass

    def on_eval_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        pass

    def should_stop(self) -> bool:
        """Return True to trigger early stopping."""
        return False
