"""
Multi-architecture comparison runner.

Phase 5 improvements:
  - Reads final metrics from saved checkpoints (not stdout parsing)
  - Generates matplotlib training-curve plots when tensorboard logs exist
  - Produces a structured Markdown report with a summary table

Usage
-----
python scripts/compare.py --models transformer mamba tiny_msa \\
    --data msa_translation --epochs 30 --output results/compare.md

python scripts/compare.py --models transformer mamba \\
    --override "trainer.mixed_precision=bf16" --plot
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Single experiment runner
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(
    model_name: str,
    epochs: int,
    data: Optional[str],
    extra_overrides: List[str],
    base_output: str,
) -> Dict:
    exp_name   = f"{model_name}_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.join(base_output, exp_name)

    cmd = [
        sys.executable, "scripts/train.py",
        f"model={model_name}",
        f"trainer.num_epochs={epochs}",
        f"experiment_name={exp_name}",
        f"output_dir={output_dir}",
    ]
    if data:
        cmd.append(f"data={data}")
    cmd += extra_overrides

    print(f"\n{'='*60}")
    print(f"[{model_name}] Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    proc = subprocess.run(cmd, capture_output=False, text=True)

    result = {"model": model_name, "output_dir": output_dir}
    if proc.returncode != 0:
        result["status"] = "FAILED"
        return result

    result["status"] = "OK"

    # Read metrics from the best checkpoint
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    metrics  = _read_best_metrics(ckpt_dir)
    result.update(metrics)

    return result


def _read_best_metrics(ckpt_dir: str) -> Dict:
    """Load metrics from the most recent best_* checkpoint in a directory."""
    if not os.path.isdir(ckpt_dir):
        return {}

    best_files = sorted(
        [f for f in os.listdir(ckpt_dir) if f.startswith("epoch") and f.endswith(".pt")],
        reverse=True,
    )
    # Fall back to last.pt
    candidates = best_files + (["last.pt"] if os.path.exists(os.path.join(ckpt_dir, "last.pt")) else [])

    for fname in candidates:
        path = os.path.join(ckpt_dir, fname)
        try:
            import torch
            ckpt = torch.load(path, map_location="cpu")
            return ckpt.get("metrics", {})
        except Exception:
            continue
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Report generation
# ─────────────────────────────────────────────────────────────────────────────

def build_markdown_table(results: List[Dict], metrics_to_show: List[str]) -> str:
    header = "| Model | " + " | ".join(metrics_to_show) + " | Status |"
    sep    = "|-------|" + "|".join(["-------"] * len(metrics_to_show)) + "|--------|"
    rows   = []
    for r in results:
        vals = []
        for m in metrics_to_show:
            v = r.get(m)
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v or "N/A"))
        rows.append("| " + r["model"] + " | " + " | ".join(vals) + f" | {r.get('status','?')} |")
    return "\n".join([header, sep] + rows)


def plot_training_curves(results: List[Dict], output_dir: str) -> Optional[str]:
    """Try to read tensorboard logs and plot loss curves. Returns image path or None."""
    try:
        from tensorboard.backend.event_processing import event_accumulator
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[compare] matplotlib or tensorboard not installed — skipping plots.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plotted = False

    for r in results:
        exp_dir  = r.get("output_dir", "")
        logs_dir = os.path.join(exp_dir, "logs")
        if not os.path.isdir(logs_dir):
            continue

        ea = event_accumulator.EventAccumulator(logs_dir)
        ea.Reload()

        for tag, ax, title in [
            ("train/step_loss", axes[0], "Train Loss"),
            ("val_loss",        axes[1], "Val Loss"),
        ]:
            if tag not in ea.Tags().get("scalars", []):
                continue
            events = ea.Scalars(tag)
            steps  = [e.step  for e in events]
            values = [e.value for e in events]
            ax.plot(steps, values, label=r["model"])
            ax.set_title(title)
            ax.set_xlabel("Step / Epoch")
            ax.legend()
            plotted = True

    if not plotted:
        plt.close(fig)
        return None

    os.makedirs(output_dir, exist_ok=True)
    img_path = os.path.join(output_dir, "training_curves.png")
    fig.tight_layout()
    fig.savefig(img_path, dpi=150)
    plt.close(fig)
    print(f"[compare] Training curves saved → {img_path}")
    return img_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models",  nargs="+", default=["transformer", "mamba"])
    parser.add_argument("--epochs",  type=int,  default=10)
    parser.add_argument("--data",    default=None, help="Data config name (e.g. wikitext)")
    parser.add_argument("--output",  default="compare_results.md")
    parser.add_argument("--metrics", nargs="+", default=["val_loss", "val_ppl", "val_bleu"])
    parser.add_argument("--override", nargs="*", default=[])
    parser.add_argument("--plot",    action="store_true", help="Generate training curve plots")
    parser.add_argument("--base_output", default="outputs/compare")
    args = parser.parse_args()

    results: List[Dict] = []
    for model_name in args.models:
        r = run_experiment(
            model_name=model_name,
            epochs=args.epochs,
            data=args.data,
            extra_overrides=args.override,
            base_output=args.base_output,
        )
        results.append(r)
        print(f"[{model_name}] → {r}")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Filter metrics to only those that actually appear in at least one result
    available_metrics = [
        m for m in args.metrics
        if any(m in r for r in results)
    ]

    table   = build_markdown_table(results, available_metrics)
    img_rel = None

    if args.plot:
        img_path = plot_training_curves(results, args.base_output)
        if img_path:
            img_rel = os.path.relpath(img_path, os.path.dirname(args.output))

    report  = f"# Architecture Comparison — {timestamp}\n\n"
    report += f"**Models**: {', '.join(args.models)}  \n"
    report += f"**Epochs**: {args.epochs}  \n"
    if args.data:
        report += f"**Data**: {args.data}  \n"
    report += "\n## Results\n\n" + table + "\n"

    if img_rel:
        report += f"\n## Training Curves\n\n![Training Curves]({img_rel})\n"

    report += "\n## Per-Model Details\n\n"
    for r in results:
        report += f"### {r['model']}\n"
        report += f"- Status: {r.get('status', '?')}\n"
        report += f"- Output: `{r.get('output_dir', 'N/A')}`\n"
        for k, v in r.items():
            if k not in ("model", "status", "output_dir"):
                report += f"- {k}: {v:.4f}\n" if isinstance(v, float) else f"- {k}: {v}\n"
        report += "\n"

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nComparison report → {args.output}\n")
    print(table)


if __name__ == "__main__":
    main()
