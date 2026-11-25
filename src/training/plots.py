"""Training-curve plotting for FoodoBERT v1 (Week 8).

Parses the HF Trainer log history (``trainer_state.json`` written into each
checkpoint) and plots training vs validation loss and masked-token accuracy.

``parse_log_history`` is pure Python (tested without plotting libs);
``plot_training_curves`` imports matplotlib lazily and no-ops with a message if
the log file is absent (i.e. before training). Figures go to
``reports/figures/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger("week8.plots")


def parse_log_history(trainer_state_json: str | Path) -> dict:
    """Extract step-indexed train/eval loss + MLM accuracy from a log.

    Accepts either a ``trainer_state.json`` path (reads its ``log_history``) or
    a dict already containing ``log_history``. Returns:
        {train: [(step, loss)], eval_loss: [(step, loss)],
         eval_accuracy: [(step, acc)]}
    """
    if isinstance(trainer_state_json, dict):
        state = trainer_state_json
    else:
        path = Path(trainer_state_json)
        if not path.exists():
            return {"train": [], "eval_loss": [], "eval_accuracy": []}
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)

    history = state.get("log_history", [])
    train, eval_loss, eval_acc = [], [], []
    for entry in history:
        step = entry.get("step")
        if "loss" in entry and "eval_loss" not in entry:
            train.append((step, entry["loss"]))
        if "eval_loss" in entry:
            eval_loss.append((step, entry["eval_loss"]))
        if "eval_mlm_accuracy" in entry:
            eval_acc.append((step, entry["eval_mlm_accuracy"]))
    return {"train": train, "eval_loss": eval_loss, "eval_accuracy": eval_acc}


def plot_training_curves(
    trainer_state_json: str | Path,
    out_png: str | Path = "reports/figures/week8_loss_curve.png",
) -> str | None:
    """Plot train/val loss (+ MLM accuracy) from a Trainer log.

    Returns the output path if a figure was written, else None (e.g. before
    training, when no log exists). Imports matplotlib lazily.
    """
    curves = parse_log_history(trainer_state_json)
    if not curves["train"] and not curves["eval_loss"]:
        logger.warning("No log history found at %s — skipping plot (not trained yet).",
                       trainer_state_json)
        return None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    has_acc = bool(curves["eval_accuracy"])
    fig, axes = plt.subplots(1, 2 if has_acc else 1, figsize=(12 if has_acc else 6, 4))
    ax_loss = axes[0] if has_acc else axes

    if curves["train"]:
        xs, ys = zip(*curves["train"])
        ax_loss.plot(xs, ys, label="train loss", color="tab:blue", alpha=0.8)
    if curves["eval_loss"]:
        xs, ys = zip(*curves["eval_loss"])
        ax_loss.plot(xs, ys, label="val loss", color="tab:red", marker="o")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("MLM loss")
    ax_loss.set_title("FoodoBERT v1 DAPT — loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    if has_acc:
        ax_acc = axes[1]
        xs, ys = zip(*curves["eval_accuracy"])
        ax_acc.plot(xs, ys, label="val MLM accuracy", color="tab:green", marker="o")
        ax_acc.set_xlabel("step")
        ax_acc.set_ylabel("masked-token accuracy")
        ax_acc.set_title("FoodoBERT v1 DAPT — MLM accuracy")
        ax_acc.legend()
        ax_acc.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    logger.info("Wrote training curves to %s", out_png)
    return str(out_png)
