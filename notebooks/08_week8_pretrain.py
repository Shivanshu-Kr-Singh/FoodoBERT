"""
Week 8 — FoodoBERT v1: Domain-Adaptive Pretraining (DAPT).
==========================================================

Continued MLM pretraining of ``bert-base-uncased`` on the Week-4 primary
culinary corpus (structured variant, 1,782,865 docs, max_length 512).

This runner has two modes:

  * **dry-run (default, runs on the Mac)** — validates the config, loads the
    tokenizer + special tokens, computes the full training plan (step/token
    budget + ETA for the free vs shared GPU), and writes the planned
    ``training_metadata.json`` template + the Week-8 report. **No training.**
  * **--train (GPU server only)** — actually runs the DAPT loop (needs torch +
    transformers Trainer + the lab GPU). Saves the checkpoint, tokenizer,
    metadata, and training curves.

Everything except ``--train`` runs without torch, so the setup is fully
prepared and validated locally; training is launched later on the GPU server
(see scripts/run_week8_gpu.sh and docs/week8_time_estimate.md).

Run:
    python notebooks/08_week8_pretrain.py                      # dry-run (plan + metadata)
    python notebooks/08_week8_pretrain.py --sanity-check       # + MLM fill-mask comparison (pending if untrained)
    python notebooks/08_week8_pretrain.py --plot               # + loss curves (if a trained log exists)
    python notebooks/08_week8_pretrain.py --train              # ACTUAL training (GPU server)
    python notebooks/08_week8_pretrain.py --train --resume models/foodobert_v1/checkpoint-20000

Outputs (dry-run):
    models/foodobert_v1/training_metadata.json   (status: NOT_TRAINED, plan + ETA)
    reports/week8_training_report.md
    reports/week8_environment.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.training.config import DaptConfig
from src.training.data import load_tokenizer
from src.training.pretrain import build_metadata, plan_dapt, write_metadata
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week8")

REPORTS_DIR = project_root / "reports"
DEFAULT_CONFIG = project_root / "configs" / "week8_dapt.yaml"


def _fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def _latest_trainer_state(output_dir) -> Path:
    """Find the most complete ``trainer_state.json`` for a training run.

    HF's ``Trainer`` always writes ``trainer_state.json`` inside a
    ``checkpoint-<step>/`` subdirectory, never directly in ``output_dir``
    itself (the final ``save_model()`` call writes ``config.json`` /
    ``model.safetensors`` flat into ``output_dir``, but NOT a fresh
    ``trainer_state.json`` — only checkpoints carry that log). Pick the
    checkpoint with the highest step number, since it has accumulated the
    longest ``log_history``.
    """
    out = Path(output_dir)
    checkpoints = sorted(
        out.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if checkpoints:
        candidate = checkpoints[-1] / "trainer_state.json"
        if candidate.exists():
            return candidate
    return out / "trainer_state.json"  # fallback (will not exist pre-training)


def write_report(config: DaptConfig, plan: dict, metadata: dict,
                 *, trained: bool, path: Path) -> None:
    """Render reports/week8_training_report.md."""
    lines: list[str] = []
    a = lines.append
    t = config.training

    a("# FoodoBERT v1 — Domain-Adaptive Pretraining")
    a("")
    a("**Week 8 — FoodoBERT**")
    a("")
    if trained:
        res = metadata.get("results", {})
        a(f"> **TRAINED.** final eval_loss = {res.get('final_eval_loss')}, "
          f"perplexity = {res.get('final_perplexity')}.")
    else:
        a("> **SETUP COMPLETE — TRAINING PENDING.** The full DAPT pipeline is "
          "built, validated, and planned. Training runs on the lab GPU server "
          "(see `scripts/run_week8_gpu.sh`). The GATE (FoodoBERT-v1 val loss < "
          "BERT-base) is evaluated after that run.")
    a("")

    # 1. Setup
    a("## 1. Training setup")
    a("")
    a("| Item | Value |")
    a("| --- | --- |")
    a(f"| Base model | `{config.model.base_model}` |")
    a("| Objective | Masked Language Modeling (MLM), dynamic masking |")
    a(f"| Special tokens | {', '.join(f'`{s}`' for s in config.model.special_tokens)} |")
    a(f"| Corpus | `{config.data.train_file}` ({config.data.variant}) |")
    a(f"| Max length | {config.data.max_length} |")
    a(f"| MLM probability | {config.mlm.mlm_probability} |")
    a(f"| Whole-word masking | {config.mlm.whole_word_masking} |")
    a(f"| Learning rate | {t.learning_rate} (warmup {t.warmup_ratio}) |")
    a(f"| Epochs | {t.num_train_epochs} |")
    a(f"| Precision | {plan['precision']} |")
    a(f"| Per-device batch | {t.per_device_train_batch_size} |")
    a(f"| Gradient accumulation | {t.gradient_accumulation_steps} |")
    a(f"| Effective batch | {t.effective_batch_size} |")
    a(f"| Early stopping patience | {t.early_stopping_patience} |")
    a("")

    # 2. Budget
    a("## 2. Training budget + ETA")
    a("")
    a("| Metric | Value |")
    a("| --- | --- |")
    a(f"| Train documents | {_fmt_int(plan['n_train_docs'])} |")
    a(f"| Val documents | {_fmt_int(plan['n_val_docs'])} |")
    a(f"| Avg tokens/doc | {plan['avg_tokens_per_doc']} |")
    a(f"| Steps/epoch | {_fmt_int(plan['steps_per_epoch'])} |")
    a(f"| Total steps | {_fmt_int(plan['total_steps'])} |")
    a(f"| Warmup steps | {_fmt_int(plan['warmup_steps'])} |")
    a(f"| Total tokens | {_fmt_int(plan['total_tokens'])} |")
    a(f"| **ETA (GPU free)** | **~{plan['eta_hours_gpu_free']} h** |")
    a(f"| **ETA (GPU shared)** | **~{plan['eta_hours_gpu_shared']} h** |")
    a("")
    a("ETA assumes BERT-base MLM throughput on the lab RTX PRO 5000 Blackwell; "
      "confirm with a 500-step timing probe at the start of the real run. See "
      "`docs/week8_time_estimate.md` for the shared-GPU analysis.")
    a("")

    # 3. GATE
    a("## 3. GATE")
    a("")
    a(f"- **Criterion:** {metadata['gate']['criterion']}")
    a(f"- **Status:** {metadata['gate']['status']}")
    a("")

    # 4. Deliverables
    a("## 4. Deliverables")
    a("")
    a("- `configs/week8_dapt.yaml` — DAPT hyperparameters")
    a("- `src/training/{config,data,pretrain,sanity_check,plots}.py` — pipeline")
    a("- `models/foodobert_v1/training_metadata.json` — plan + metadata")
    a("- `scripts/run_week8_gpu.sh` — GPU-server launch instructions")
    a("- `reports/week8_training_report.md` — this report")
    if trained:
        a("- `models/foodobert_v1/` — trained checkpoint + tokenizer")
        a("- `reports/figures/week8_loss_curve.png` — training curves")
        a("- `reports/week8_sanity_check.md` — MLM fill-mask comparison")
    a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 8 FoodoBERT v1 DAPT.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--train", action="store_true",
                        help="Run ACTUAL training (GPU server; needs torch).")
    parser.add_argument("--resume", default=None,
                        help="Resume from a checkpoint dir (with --train).")
    parser.add_argument("--sanity-check", action="store_true",
                        help="Run the MLM fill-mask comparison (pending if untrained).")
    parser.add_argument("--plot", action="store_true",
                        help="Plot training curves from the Trainer log if present.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = DaptConfig.from_yaml(args.config)
    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week8_environment.json"))

    logger.info("=== Week 8: FoodoBERT v1 DAPT (%s) ===",
                "TRAIN" if args.train else "DRY-RUN / SETUP")

    # Validate config + confirm tokenizer loads with special tokens.
    logger.info("Config valid. Loading tokenizer %s + %d special tokens ...",
                config.model.base_model, len(config.model.special_tokens))
    tokenizer = load_tokenizer(config.model.base_model, config.model.special_tokens)
    logger.info("Tokenizer OK: vocab size %d (incl. special tokens).", len(tokenizer))

    plan = plan_dapt(config)
    logger.info("Plan: %s train docs, %s total steps, ETA ~%sh (free) / ~%sh (shared).",
                _fmt_int(plan["n_train_docs"]), _fmt_int(plan["total_steps"]),
                plan["eta_hours_gpu_free"], plan["eta_hours_gpu_shared"])

    trained = False
    if args.train:
        logger.info("Launching ACTUAL training (run_dapt) ...")
        from src.training.pretrain import run_dapt
        results = run_dapt(config, resume_from_checkpoint=args.resume)
        metadata = build_metadata(config, plan, status="TRAINED")
        metadata["results"] = results
        trained = True
    else:
        metadata = build_metadata(config, plan, status="NOT_TRAINED")
        write_metadata(metadata, config.training.output_dir)
        logger.info("Wrote plan metadata to %s/training_metadata.json "
                    "(status NOT_TRAINED).", config.training.output_dir)

    # Optional sanity check.
    if args.sanity_check:
        from src.training.sanity_check import compare_models, write_sanity_report
        result = compare_models(
            base_model=config.model.base_model,
            foodobert_path=config.training.output_dir,
            prompts=config.sanity_prompts or None,
        )
        write_sanity_report(result, REPORTS_DIR / "week8_sanity_check.md")
        logger.info("Sanity check: %s", result["status"])

    # Optional plot.
    if args.plot:
        from src.training.plots import plot_training_curves
        # The Trainer writes trainer_state.json inside each checkpoint-N/
        # subdirectory, never directly in output_dir itself; pick the
        # highest-numbered checkpoint (the most complete log_history) rather
        # than a flat output_dir/trainer_state.json path that never exists.
        state = _latest_trainer_state(config.training.output_dir)
        out = plot_training_curves(state, REPORTS_DIR / "figures" / "week8_loss_curve.png")
        logger.info("Plot: %s", out or "no training log yet")

    write_report(config, plan, metadata, trained=trained,
                 path=REPORTS_DIR / "week8_training_report.md")

    # Mirror metadata into reports for convenience.
    (REPORTS_DIR / "week8_training_stats.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    logger.info("=== Week 8 %s complete ===", "training" if trained else "setup")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
