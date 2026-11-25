"""Qualitative fill-mask comparison across all 4 registered models (Week 10+).

Same methodology as Week 8's own `sanity_check.py` (BERT-base vs FoodoBERT-v1
on 6 culinary prompts), extended to all 4 models in the registry:
BERT-base, FoodoBERT-v1 (ours), RecipeBERT, CookBERT.

This is the cheapest, fastest signal of "how is our model doing vs the
literature" — no fine-tuning, no gold labels needed, runs in minutes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.evaluation.model_registry import MODEL_SPECS, load_model_and_tokenizer

logger = logging.getLogger("week10.fill_mask_comparison")

# Reuses Week 8's prompt set (reports/week8_sanity_check.md) plus a couple
# of extras that specifically probe PROCESS-type vocabulary (relevant to the
# later entity-aware-masking ablation).
DEFAULT_PROMPTS = [
    "Add the [MASK] to the pan.",
    "[MASK] the onions until golden.",
    "Cut the [MASK] into small pieces.",
    "Bake the [MASK] for 20 minutes.",
    "Season with salt and [MASK].",
    "Do I have to [MASK] the apple?",      # CookBERT's own published example
    "[MASK] the water.",                   # CookBERT's own published example
]


def run_fill_mask_comparison(
    prompts: list[str] | None = None,
    top_k: int = 5,
    model_keys: list[str] | None = None,
) -> dict:
    """Run the fill-mask pipeline for every prompt, across every model.

    Returns {prompt: {model_key: [(token, score), ...]}}.
    """
    from transformers import pipeline

    prompts = prompts if prompts is not None else DEFAULT_PROMPTS
    specs = [s for s in MODEL_SPECS if model_keys is None or s.key in model_keys]

    results: dict[str, dict[str, list]] = {p: {} for p in prompts}
    for spec in specs:
        logger.info("Loading %s ...", spec.label)
        tokenizer, model = load_model_and_tokenizer(spec)
        fm = pipeline("fill-mask", model=model, tokenizer=tokenizer, top_k=top_k)
        for prompt in prompts:
            preds = fm(prompt)
            results[prompt][spec.key] = [
                (p["token_str"].strip(), round(float(p["score"]), 4)) for p in preds
            ]
        del model, tokenizer
    return results


def write_comparison_report(results: dict, out_path: str | Path) -> Path:
    """Render the 4-way fill-mask comparison as a markdown table + JSON."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    specs_by_key = {s.key: s for s in MODEL_SPECS}
    present_keys = sorted(
        {k for preds in results.values() for k in preds},
        key=lambda k: [s.key for s in MODEL_SPECS].index(k),
    )

    lines = ["# Qualitative fill-mask comparison — FoodoBERT-v1 vs. BERT-base, "
             "RecipeBERT, CookBERT", ""]
    header = "| Prompt | " + " | ".join(specs_by_key[k].label for k in present_keys) + " |"
    sep = "| --- | " + " | ".join("---" for _ in present_keys) + " |"
    lines += [header, sep]
    for prompt, by_model in results.items():
        row = [f"`{prompt}`"]
        for k in present_keys:
            preds = by_model.get(k, [])
            row.append(", ".join(f"{t}({s})" for t, s in preds))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    return out_path
