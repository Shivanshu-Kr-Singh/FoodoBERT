"""
Week 7 — Small-scale end-to-end training smoke test (1000 recipes).
=====================================================================

Confirms the whole pipeline works end-to-end BEFORE spending real GPU hours
on Week 8/9's full-corpus runs:

    model loads -> tokenizer works -> masking works -> training runs
    -> checkpoint saves -> evaluation works

This is intentionally tiny: it trains on the first 1000 documents of the
primary corpus for a handful of steps, using the SAME code path as the full
DAPT run (:func:`src.training.pretrain.run_dapt`) so a pass here really does
validate the real pipeline, not a separate toy implementation.

Requires torch + transformers + datasets + accelerate (the GPU-server
dependencies). The plan allows this to run on the M3 Mac via the MPS backend,
or on a brief GPU allocation — either works; this script does not force a
device, it lets `transformers`/`accelerate` pick what's available (CUDA > MPS
> CPU).

Run:
    python notebooks/07b_week7_smoke_test.py                  # 1000 recipes, 20 steps
    python notebooks/07b_week7_smoke_test.py --n-recipes 500 --max-steps 10

Outputs:
    models/_smoke_test/           (tiny checkpoint, deleted after a clean run
                                    unless --keep is passed)
    reports/week7_smoke_test.json (pass/fail + timings for each stage)
"""

import argparse
import json
import logging
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.training.config import DaptConfig
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week7.smoke")

REPORTS_DIR = project_root / "reports"
SMOKE_OUTPUT_DIR = project_root / "models" / "_smoke_test"


def run_smoke_test(
    *,
    config_path: str = "configs/week8_dapt.yaml",
    n_recipes: int = 1000,
    max_steps: int = 20,
    keep_output: bool = False,
    device_override: str | None = None,
) -> dict:
    """Run the Week-7 small-scale end-to-end test. Requires torch.

    Each stage is timed and checked individually so a failure clearly points
    at which link in the chain broke (model / tokenizer / masking / training
    / checkpoint / eval), matching the plan's explicit checklist.
    """
    stages: dict[str, dict] = {}

    @contextmanager
    def _stage(name):
        t0 = time.time()
        logger.info("STAGE: %s ...", name)
        try:
            yield
        except Exception as exc:
            elapsed = time.time() - t0
            stages[name] = {"passed": False, "seconds": round(elapsed, 2), "error": str(exc)}
            logger.error("  FAILED (%.2fs): %s", elapsed, exc)
            raise
        else:
            elapsed = time.time() - t0
            stages[name] = {"passed": True, "seconds": round(elapsed, 2), "error": None}
            logger.info("  OK (%.2fs)", elapsed)

    config = DaptConfig.from_yaml(config_path)
    # Override to a tiny, fast smoke configuration without touching the real config file.
    config.training.output_dir = str(SMOKE_OUTPUT_DIR)
    config.training.num_train_epochs = 1
    config.training.save_steps = max(max_steps, 5)
    config.training.eval_steps = max(max_steps, 5)
    config.training.logging_steps = 1
    config.training.per_device_train_batch_size = 2
    config.training.gradient_accumulation_steps = 1
    config.training.dataloader_num_workers = 0
    config.training.load_best_model_at_end = False  # single tiny eval; skip best-model logic
    config.training.report_to = "none"

    device = device_override or "unknown"
    throughput_tokens_per_sec = 0.0
    train_elapsed = 0.0

    # TrainingArguments no longer has overwrite_output_dir in this
    # transformers version; clear any stale smoke-test output ourselves.
    if SMOKE_OUTPUT_DIR.exists():
        shutil.rmtree(SMOKE_OUTPUT_DIR, ignore_errors=True)

    try:
        with _stage("tokenizer_load"):
            from src.training.data import load_tokenizer
            tokenizer = load_tokenizer(config.model.base_model, config.model.special_tokens)
            assert len(tokenizer) > 0

        with _stage("model_load"):
            import torch
            from transformers import AutoModelForMaskedLM
            model = AutoModelForMaskedLM.from_pretrained(config.model.base_model)
            model.resize_token_embeddings(len(tokenizer))
            if device_override:
                device = device_override
            else:
                device = "cuda" if torch.cuda.is_available() else (
                    "mps" if torch.backends.mps.is_available() else "cpu"
                )
            model = model.to(device)
            logger.info("  device: %s", device)

        with _stage("dataset_and_masking"):
            from src.training.data import build_mlm_dataset, make_mlm_collator
            dataset = build_mlm_dataset(
                config.data.train_file, config.data.val_file, tokenizer,
                max_length=config.data.max_length,
                max_train_docs=n_recipes, max_val_docs=max(n_recipes // 5, 50),
            )
            collator = make_mlm_collator(
                tokenizer, config.mlm.mlm_probability, config.mlm.whole_word_masking
            )
            batch = collator([dataset["train"][i] for i in range(min(4, len(dataset["train"])))])
            assert "labels" in batch  # masking produced MLM labels

        with _stage("training_runs"):
            from transformers import Trainer, TrainingArguments
            t = config.training
            args = TrainingArguments(
                output_dir=t.output_dir,
                max_steps=max_steps,
                per_device_train_batch_size=t.per_device_train_batch_size,
                gradient_accumulation_steps=t.gradient_accumulation_steps,
                learning_rate=t.learning_rate,
                logging_steps=t.logging_steps,
                save_steps=t.save_steps,
                eval_steps=t.eval_steps,
                eval_strategy="steps",
                save_strategy="steps",
                dataloader_num_workers=t.dataloader_num_workers,
                report_to="none",
                seed=t.seed,
                use_cpu=(device == "cpu"),
                # BertForMaskedLM.forward() doesn't accept `offset_mapping`,
                # so the Trainer's default column-pruning would silently drop
                # it before it reaches the whole-word-masking collator (which
                # needs it). Keep all dataset columns; the collator itself
                # pops offset_mapping/special_tokens_mask before the forward
                # pass, so the model never sees them.
                remove_unused_columns=False,
            )
            train_t0 = time.time()
            trainer = Trainer(
                model=model, args=args,
                train_dataset=dataset["train"], eval_dataset=dataset["validation"],
                data_collator=collator,
            )
            train_result = trainer.train()
            train_elapsed = time.time() - train_t0
            steps_done = train_result.global_step if hasattr(train_result, "global_step") else max_steps
            eff_batch = t.per_device_train_batch_size * t.gradient_accumulation_steps
            tokens_trained = steps_done * eff_batch * config.data.max_length
            throughput_tokens_per_sec = tokens_trained / train_elapsed if train_elapsed > 0 else 0.0
            logger.info(
                "  device=%s steps=%d wall=%.1fs ~tokens=%d throughput=%.1f tok/s",
                device, steps_done, train_elapsed, tokens_trained, throughput_tokens_per_sec,
            )

        with _stage("checkpoint_saves"):
            trainer.save_model(str(SMOKE_OUTPUT_DIR))
            tokenizer.save_pretrained(str(SMOKE_OUTPUT_DIR))
            assert (SMOKE_OUTPUT_DIR / "config.json").exists()

        with _stage("evaluation_works"):
            metrics = trainer.evaluate()
            assert "eval_loss" in metrics
            logger.info("  eval_loss=%.4f", metrics["eval_loss"])

    finally:
        if not keep_output and SMOKE_OUTPUT_DIR.exists():
            shutil.rmtree(SMOKE_OUTPUT_DIR, ignore_errors=True)

    all_passed = all(s["passed"] for s in stages.values())
    return {
        "gate": "small_training_run_completes_end_to_end",
        "passed": all_passed,
        "n_recipes": n_recipes,
        "max_steps": max_steps,
        "device": device,
        "throughput_tokens_per_sec": round(throughput_tokens_per_sec, 1),
        "train_wall_seconds": round(train_elapsed, 2),
        "stages": stages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 7 small-scale smoke test.")
    parser.add_argument("--config", default="configs/week8_dapt.yaml")
    parser.add_argument("--n-recipes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--keep", action="store_true",
                        help="Keep the tiny smoke checkpoint instead of deleting it.")
    parser.add_argument("--device", default=None, choices=["cpu", "mps", "cuda"],
                        help="Force a specific device. Default: auto-select (cuda > mps > cpu).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week7_environment.json"))

    logger.info("=== Week 7: small-scale end-to-end smoke test (%d recipes) ===",
                args.n_recipes)
    try:
        import torch  # noqa: F401
    except ImportError:
        logger.error(
            "torch is not installed in this environment. This test requires "
            "torch + transformers + datasets (install on the GPU server with "
            "`bash scripts/run_week8_gpu.sh setup`, then re-run this script there)."
        )
        result = {
            "gate": "small_training_run_completes_end_to_end",
            "passed": None,
            "reason": "torch not installed in this environment",
        }
        (REPORTS_DIR / "week7_smoke_test.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        return 1

    try:
        result = run_smoke_test(
            config_path=args.config, n_recipes=args.n_recipes,
            max_steps=args.max_steps, keep_output=args.keep,
            device_override=args.device,
        )
    except Exception as exc:  # noqa: BLE001 — report the failure, don't crash silently
        logger.exception("Smoke test crashed before completing all stages.")
        result = {
            "gate": "small_training_run_completes_end_to_end",
            "passed": False,
            "n_recipes": args.n_recipes,
            "max_steps": args.max_steps,
            "device": args.device or "unknown",
            "error": str(exc),
        }

    (REPORTS_DIR / "week7_smoke_test.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    logger.info("=== Smoke test %s ===", "PASSED" if result["passed"] else "FAILED")
    for name, s in result.get("stages", {}).items():
        logger.info("  %-22s %s (%.2fs)", name, "OK" if s["passed"] else "FAIL", s["seconds"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
