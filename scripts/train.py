"""
Single-experiment training entry point.

Usage examples
--------------
# Single GPU, default config (Transformer on WikiText)
python scripts/train.py

# TinyMSA machine translation
python scripts/train.py +experiment=tiny_msa_mt

# Resume from checkpoint
python scripts/train.py +experiment=tiny_msa_mt resume_from=outputs/tiny_msa_mt/checkpoints/last.pt

# Override any config value on the command line
python scripts/train.py model=mamba trainer=ddp trainer.num_epochs=30

# Enable BLEU evaluation every 5 epochs
python scripts/train.py +experiment=tiny_msa_mt +bleu_eval_every=5

# Multi-GPU via accelerate
accelerate launch --num_processes 4 scripts/train.py +experiment=tiny_msa_mt trainer=ddp

# Hyperparameter sweep
python scripts/sweep.py +sweep=tiny_msa_sweep
"""

import os
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    from callbacks import (BLEUCallback, CheckpointCallback,
                           EarlyStoppingCallback, MetricLoggerCallback)
    from data import build_dataset
    from models import build_model
    from trainers import DistributedTrainer

    print(OmegaConf.to_yaml(cfg))

    model       = build_model(cfg.model)
    data_module = build_dataset(cfg.data)

    # Let the model know the tokenizer (needed for BLEU generation)
    data_module.setup()
    if hasattr(data_module, "tgt_tokenizer") and hasattr(model, "tgt_tokenizer"):
        model.tgt_tokenizer = data_module.tgt_tokenizer
    if hasattr(data_module, "tgt_tokenizer") and hasattr(model, "set_pad_id"):
        model.set_pad_id(data_module.tgt_tokenizer.pad_token_id)

    # ------------------------------------------------------------------
    # Build callbacks
    # ------------------------------------------------------------------
    monitor    = cfg.trainer.get("monitor", "val_loss")
    monitor_mode = "min" if "loss" in monitor or "ppl" in monitor else "max"

    callbacks = [
        MetricLoggerCallback(),
        CheckpointCallback(
            monitor=monitor,
            mode=monitor_mode,
            save_top_k=cfg.trainer.get("save_top_k", 3),
            save_last=True,
        ),
        EarlyStoppingCallback(
            monitor=monitor,
            mode=monitor_mode,
            patience=cfg.trainer.get("early_stopping_patience", 10),
        ),
    ]

    # Optional: BLEU evaluation (only meaningful for seq2seq models)
    bleu_every = cfg.get("bleu_eval_every", 0)
    if bleu_every > 0:
        callbacks.append(BLEUCallback(eval_every=bleu_every))

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    trainer      = DistributedTrainer(cfg, model, data_module, callbacks)
    final_metrics = trainer.train()

    print("\nTraining complete.")
    print("Final metrics:", final_metrics)

    # Save final metrics as JSON for compare.py to read
    import json
    metrics_path = os.path.join(cfg.output_dir, "final_metrics.json")
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)


if __name__ == "__main__":
    main()
