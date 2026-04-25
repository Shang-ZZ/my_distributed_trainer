from typing import TYPE_CHECKING, Dict

from callbacks.base import Callback

if TYPE_CHECKING:
    from trainers.distributed_trainer import DistributedTrainer


class MetricLoggerCallback(Callback):
    """Log metrics to Accelerate trackers (WandB / TensorBoard)."""

    def on_epoch_end(
        self,
        trainer: "DistributedTrainer",
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        if not trainer.accelerator.is_main_process:
            return
        trainer.accelerator.log(metrics, step=epoch)

    def on_step_end(
        self,
        trainer: "DistributedTrainer",
        global_step: int,
        loss: float,
    ) -> None:
        log_every = trainer.cfg.trainer.get("log_every_n_steps", 50)
        if global_step % log_every == 0 and trainer.accelerator.is_main_process:
            trainer.accelerator.log({"train/step_loss": loss}, step=global_step)
