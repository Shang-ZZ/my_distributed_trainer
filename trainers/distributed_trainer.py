import os
from typing import Any, Dict, List, Optional

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from callbacks.base import Callback
from data.base import BaseDataModule
from models.base import BaseModel
from utils.logging import setup_logger
from utils.profiling import MemoryTracker


class DistributedTrainer:
    """
    Accelerate-based training engine.

    Phase 4 additions:
      - save_checkpoint() now includes optimizer + scheduler state
      - load_checkpoint() restores full training state for seamless resume
      - _validate() syncs metrics across all processes (fixes DDP divergence)
      - _train_epoch() calls model.set_epoch() if defined (teacher forcing decay)
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: BaseModel,
        data_module: BaseDataModule,
        callbacks: Optional[List[Callback]] = None,
    ):
        self.cfg = cfg
        self.model = model
        self.data_module = data_module
        self.callbacks = callbacks or []

        self.accelerator = self._build_accelerator()
        self.logger = setup_logger(
            log_file=os.path.join(cfg.output_dir, "train.log"),
            rank=self.accelerator.process_index,
        )
        self.mem = MemoryTracker()
        self.global_step = 0
        self.start_epoch = 0
        self._stop_training = False

        # Set after accelerator.prepare() — used by callbacks for full state save
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler = None
        self.val_loader = None   # stored so callbacks (e.g. BLEUCallback) can access it

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, float]:
        set_seed(self.cfg.get("seed", 42))
        self.data_module.setup()

        train_loader = self.data_module.train_dataloader()
        val_loader   = self.data_module.val_dataloader()
        optimizer    = self._build_optimizer()
        scheduler    = self._build_scheduler(optimizer, steps_per_epoch=len(train_loader))

        (
            self.model,
            optimizer,
            train_loader,
            val_loader,
            scheduler,
        ) = self.accelerator.prepare(
            self.model, optimizer, train_loader, val_loader, scheduler
        )

        # Store for callbacks and resume
        self.optimizer  = optimizer
        self.scheduler  = scheduler
        self.val_loader = val_loader

        # Phase 4: Resume from checkpoint
        resume_path = self.cfg.get("resume_from", None)
        if resume_path and os.path.isfile(resume_path):
            self._load_checkpoint(resume_path)

        self.accelerator.init_trackers(
            project_name=self.cfg.get("project_name", "distributed_trainer"),
            config=OmegaConf.to_container(self.cfg, resolve=True),
            init_kwargs=self._tracker_kwargs(),
        )

        self._call("on_train_start")
        self.accelerator.print(
            f"\nModel: {self.model.__class__.__name__} | "
            f"Params: {self._count_params():,}\n"
            f"Strategy: {self.cfg.trainer.get('strategy', 'ddp')} | "
            f"Precision: {self.cfg.trainer.get('mixed_precision', 'no')} | "
            f"Grad accum: {self.cfg.trainer.gradient_accumulation_steps}\n"
            + (f"Resuming from epoch {self.start_epoch}\n" if self.start_epoch > 0 else "")
        )

        num_epochs = self.cfg.trainer.num_epochs
        final_metrics: Dict[str, float] = {}

        for epoch in range(self.start_epoch, num_epochs):
            if self._stop_training:
                break

            self._call("on_epoch_start", epoch=epoch)
            train_metrics = self._train_epoch(epoch, train_loader, optimizer, scheduler)
            val_metrics   = self._validate(epoch, val_loader)

            all_metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            self.accelerator.print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                + " | ".join(f"{k}={v:.4f}" for k, v in all_metrics.items() if k != "epoch")
                + f"  {self.mem.log()}"
            )

            self._call("on_epoch_end", epoch=epoch, metrics=all_metrics)
            final_metrics = all_metrics

            # Phase 4: broadcast stop decision from rank 0 to all ranks
            if any(cb.should_stop() for cb in self.callbacks):
                self._stop_training = True
            self._stop_training = self._sync_flag(self._stop_training)

        self._call("on_train_end")
        self.accelerator.end_training()
        return final_metrics

    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        """Save full training state: model + optimizer + scheduler + metadata."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        ckpt: Dict[str, Any] = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": unwrapped.state_dict(),
            "metrics": metrics,
            "cfg": OmegaConf.to_container(self.cfg, resolve=True),
        }
        if self.optimizer is not None:
            ckpt["optimizer_state_dict"] = self.optimizer.state_dict()
        if self.scheduler is not None:
            ckpt["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str) -> Dict:
        """Public helper to load a checkpoint for inference (model weights only)."""
        ckpt = torch.load(path, map_location="cpu")
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.load_state_dict(ckpt["model_state_dict"])
        return ckpt

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_checkpoint(self, path: str) -> None:
        """Restore complete training state for resuming."""
        ckpt = torch.load(path, map_location="cpu")
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.load_state_dict(ckpt["model_state_dict"])

        if self.optimizer is not None and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.global_step = ckpt.get("global_step", 0)
        self.accelerator.print(
            f"[Resume] Loaded checkpoint from {path} "
            f"(epoch={ckpt.get('epoch', '?')}, "
            f"metrics={ckpt.get('metrics', {})})"
        )

    def _train_epoch(
        self,
        epoch: int,
        train_loader,
        optimizer,
        scheduler,
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        max_grad_norm = self.cfg.trainer.get("max_grad_norm", 1.0)

        # Phase 4: teacher forcing decay or any per-epoch model state
        unwrapped = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped, "set_epoch"):
            unwrapped.set_epoch(epoch, self.cfg.trainer.num_epochs)

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1} [train]",
            disable=not self.accelerator.is_main_process,
        )

        for step, batch in enumerate(progress):
            with self.accelerator.accumulate(self.model):
                outputs = self.model(batch)
                loss = outputs["loss"]
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    self.global_step += 1

            loss_val = loss.detach().float().item()
            total_loss += loss_val
            progress.set_postfix(
                loss=f"{loss_val:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )
            self._call("on_step_end", global_step=self.global_step, loss=loss_val)

        avg_loss = total_loss / max(len(train_loader), 1)
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def _validate(self, epoch: int, val_loader) -> Dict[str, float]:
        self._call("on_eval_start", epoch=epoch)
        self.model.eval()

        all_metrics: Dict[str, float] = {}
        total_loss = 0.0

        progress = tqdm(
            val_loader,
            desc=f"Epoch {epoch + 1} [val]",
            disable=not self.accelerator.is_main_process,
        )

        for batch in progress:
            outputs = self.model(batch)
            total_loss += outputs["loss"].detach().float().item()

            unwrapped = self.accelerator.unwrap_model(self.model)
            step_metrics = unwrapped.compute_metrics(batch, outputs)
            for k, v in step_metrics.items():
                all_metrics[k] = all_metrics.get(k, 0.0) + v

        n = max(len(val_loader), 1)
        all_metrics = {k: v / n for k, v in all_metrics.items()}
        if "val_loss" not in all_metrics:
            all_metrics["val_loss"] = total_loss / n

        # Phase 4: sync metrics across all DDP processes so EarlyStopping
        # sees the same value on every rank
        all_metrics = self._sync_metrics(all_metrics)

        self._call("on_eval_end", epoch=epoch, metrics=all_metrics)
        return all_metrics

    def _sync_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Average metrics across all processes (no-op on single GPU)."""
        if self.accelerator.num_processes <= 1:
            return metrics
        synced = {}
        for k, v in metrics.items():
            t = torch.tensor(v, device=self.accelerator.device)
            synced[k] = self.accelerator.reduce(t, reduction="mean").item()
        return synced

    def _sync_flag(self, flag: bool) -> bool:
        """Broadcast a boolean flag from rank 0 to all ranks."""
        if self.accelerator.num_processes <= 1:
            return flag
        t = torch.tensor(int(flag), device=self.accelerator.device)
        self.accelerator.reduce(t, reduction="sum")
        return bool(t.item() > 0)

    def _build_accelerator(self) -> Accelerator:
        project_config = ProjectConfiguration(
            project_dir=self.cfg.output_dir,
            logging_dir=os.path.join(self.cfg.output_dir, "logs"),
        )
        log_with = self.cfg.trainer.get("log_with", "tensorboard")
        return Accelerator(
            mixed_precision=self.cfg.trainer.get("mixed_precision", "no"),
            gradient_accumulation_steps=self.cfg.trainer.get(
                "gradient_accumulation_steps", 1
            ),
            log_with=log_with,
            project_config=project_config,
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_cfg = self.cfg.optimizer
        param_groups = self.accelerator.unwrap_model(self.model).get_param_groups()

        for g in param_groups:
            if "weight_decay" not in g:
                g["weight_decay"] = opt_cfg.get("weight_decay", 0.01)

        name = opt_cfg.get("name", "adamw").lower()
        lr   = opt_cfg.get("lr", 3e-4)

        if name == "adamw":
            return torch.optim.AdamW(
                param_groups,
                lr=lr,
                betas=tuple(opt_cfg.get("betas", [0.9, 0.95])),
                eps=opt_cfg.get("eps", 1e-8),
            )
        if name == "adam":
            return torch.optim.Adam(param_groups, lr=lr)
        if name == "sgd":
            return torch.optim.SGD(
                param_groups, lr=lr, momentum=opt_cfg.get("momentum", 0.9)
            )
        raise ValueError(f"Unknown optimizer: {name}")

    def _build_scheduler(self, optimizer, steps_per_epoch: int):
        sched_cfg    = self.cfg.trainer.get("scheduler", {})
        name         = sched_cfg.get("name", "cosine")
        total_steps  = self.cfg.trainer.num_epochs * steps_per_epoch
        warmup_steps = sched_cfg.get("warmup_steps", 0)

        if name == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
            warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
            cosine = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))
            if warmup_steps > 0:
                return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
            return cosine
        if name == "constant":
            from torch.optim.lr_scheduler import ConstantLR
            return ConstantLR(optimizer, factor=1.0)
        if name == "linear":
            from torch.optim.lr_scheduler import LinearLR
            return LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps)
        raise ValueError(f"Unknown scheduler: {name}")

    def _tracker_kwargs(self) -> Dict[str, Any]:
        wandb_cfg = self.cfg.get("wandb", {})
        return {
            "wandb": {
                "name":   self.cfg.get("experiment_name", "experiment"),
                "tags":   list(wandb_cfg.get("tags", [])),
                "entity": wandb_cfg.get("entity", None),
            }
        }

    def _call(self, hook: str, **kwargs) -> None:
        method_name = hook if hook.startswith("on_") else f"on_{hook}"
        for cb in self.callbacks:
            getattr(cb, method_name)(trainer=self, **kwargs)

    def _count_params(self) -> int:
        return self.accelerator.unwrap_model(self.model).num_parameters()
