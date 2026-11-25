"""Qualitative MLM sanity check for FoodoBERT v1 (Week 8).

Compares masked-token predictions of ``bert-base-uncased`` against the trained
FoodoBERT-v1 on a handful of culinary fill-mask prompts. This is a **sanity
check, not the evaluation** — it shows, anecdotally, whether domain adaptation
moved predictions toward culinary vocabulary.

``torch`` and the HF ``fill-mask`` pipeline are imported lazily, so this module
imports on the Mac; the actual comparison runs where a trained checkpoint and
torch are available (the GPU server, or the Mac for inference once the
checkpoint is copied back).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

logger = logging.getLogger("week8.sanity")

# The three prompts from the plan, plus culinary extras.
DEFAULT_PROMPTS = [
    "Add the [MASK] to the pan.",
    "[MASK] the onions until golden.",
    "Cut the [MASK] into small pieces.",
    "Bake the [MASK] for 20 minutes.",
    "Season with salt and [MASK].",
    "Stir the [MASK] until smooth.",
]

# Loose expectations (documented, not asserted) for the plan prompts.
EXPECTATIONS = {
    "[MASK] the onions until golden.": "a cooking verb (sauté / fry / cook / brown)",
    "Cut the [MASK] into small pieces.": "a food item",
    "Add the [MASK] to the pan.": "an ingredient",
}


def _is_trained_checkpoint(model_path: str | Path) -> bool:
    """True if ``model_path`` looks like a saved HF model (has weights)."""
    p = Path(model_path)
    if not p.exists():
        return False
    for name in ("model.safetensors", "pytorch_model.bin", "tf_model.h5"):
        if (p / name).exists():
            return True
    return False


def _tokenizer_dir(model_path: str | Path) -> Path:
    """FoodoBERT saves its tokenizer under ``<output_dir>/tokenizer/`` (the
    plan's ``models/foodobert_v1/tokenizer/`` deliverable); fall back to
    ``model_path`` itself (e.g. for the stock ``bert-base-uncased`` base model,
    which has no such subdirectory).
    """
    p = Path(model_path)
    sub = p / "tokenizer"
    return sub if sub.exists() else p


def fill_mask_topk(model_path: str | Path, prompts: list[str], k: int = 5) -> dict:
    """Run the HF fill-mask pipeline for each prompt. Lazily imports torch/HF.

    Returns {prompt: [(token, score), ...]}. Raises a clear error if the model
    is a local HF id that can be loaded; use :func:`compare_models` for the
    graceful not-trained-yet handling.
    """
    from transformers import AutoModelForMaskedLM, AutoTokenizer, pipeline

    model = AutoModelForMaskedLM.from_pretrained(str(model_path))
    tokenizer = AutoTokenizer.from_pretrained(str(_tokenizer_dir(model_path)))
    fm = pipeline("fill-mask", model=model, tokenizer=tokenizer, top_k=k)
    out: dict[str, list] = {}
    for prompt in prompts:
        preds = fm(prompt)
        out[prompt] = [(p["token_str"].strip(), round(float(p["score"]), 4)) for p in preds]
    return out


def compare_models(
    base_model: str = "bert-base-uncased",
    foodobert_path: str | Path = "models/foodobert_v1",
    prompts: list[str] | None = None,
    k: int = 5,
) -> dict:
    """Compare base BERT vs FoodoBERT-v1 top-k fill-mask predictions.

    If FoodoBERT-v1 has not been trained yet (no weights in ``foodobert_path``),
    returns a ``status: pending`` result instead of failing — the comparison is
    produced after training on the GPU server.
    """
    prompts = prompts if prompts is not None else DEFAULT_PROMPTS

    if not _is_trained_checkpoint(foodobert_path):
        return {
            "status": "pending",
            "reason": f"FoodoBERT-v1 not trained yet (no weights in {foodobert_path})",
            "prompts": prompts,
            "expectations": EXPECTATIONS,
        }

    base_preds = fill_mask_topk(base_model, prompts, k=k)
    food_preds = fill_mask_topk(foodobert_path, prompts, k=k)
    rows = []
    for prompt in prompts:
        rows.append({
            "prompt": prompt,
            "expectation": EXPECTATIONS.get(prompt, ""),
            "bert_base_topk": base_preds.get(prompt, []),
            "foodobert_v1_topk": food_preds.get(prompt, []),
        })
    return {"status": "computed", "comparison": rows}


def write_sanity_report(result: dict, out_path: str | Path) -> Path:
    """Write the sanity-check comparison to a markdown file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# FoodoBERT v1 — Qualitative MLM Sanity Check", ""]
    if result.get("status") == "pending":
        lines += [
            "> **PENDING TRAINING.** " + result.get("reason", ""),
            "",
            "Prompts prepared for the comparison once FoodoBERT-v1 is trained:",
            "",
        ]
        for p in result.get("prompts", []):
            exp = result.get("expectations", {}).get(p, "")
            lines.append(f"- `{p}`" + (f" — expect {exp}" if exp else ""))
    else:
        lines += ["| Prompt | Expectation | BERT-base top-5 | FoodoBERT-v1 top-5 |",
                  "| --- | --- | --- | --- |"]
        for r in result["comparison"]:
            b = ", ".join(f"{t}({s})" for t, s in r["bert_base_topk"])
            f = ", ".join(f"{t}({s})" for t, s in r["foodobert_v1_topk"])
            lines.append(f"| `{r['prompt']}` | {r['expectation']} | {b} | {f} |")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    return out_path
