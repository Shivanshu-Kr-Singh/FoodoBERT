"""Fine-tune and SAVE a token-classification (NER) model for the Week 13 pipeline.

Run:  python -m src.pipeline.train_ner --model foodobert_v1 --n 20000 --epochs 2 \
          --out models/foodobert_v1_ner
Same silver sample, hyper-parameters and 4-label schema as the Week 10 comparison
(src/evaluation/ner_finetune.py); the difference is only that the weights are kept.
Also scores the gold set and writes <out>/gold_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="foodobert_v1")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "models/foodobert_v1_ner"))
    a = ap.parse_args()

    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    from src.evaluation.gold_ner import SILVER_LABELS, evaluate_predictions, load_gold_test
    from src.evaluation.head_models import build_head_model
    from src.evaluation.model_registry import get_model_spec
    from src.evaluation.ner_finetune import (
        build_label_maps,
        build_ner_dataset,
        load_silver_sentences,
        predict_bio_tags,
        sample_silver_sentence_ids,
    )
    from src.utils.reproducibility import set_seed

    set_seed(a.seed)
    label2id, id2label = build_label_maps(SILVER_LABELS)
    tok, model = build_head_model(get_model_spec(a.model), AutoModelForTokenClassification,
                                  num_labels=len(label2id), id2label=id2label, label2id=label2id)
    rows = load_silver_sentences(sample_silver_sentence_ids(a.n, 42))
    ds = build_ner_dataset(rows, tok, label2id, max_length=128)
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(output_dir=tmp, num_train_epochs=a.epochs, learning_rate=a.lr,
                                 per_device_train_batch_size=a.batch, save_strategy="no",
                                 eval_strategy="no", logging_steps=100, report_to="none",
                                 seed=a.seed, remove_unused_columns=False, disable_tqdm=True)
        tr = Trainer(model=model, args=args, train_dataset=ds,
                     data_collator=DataCollatorForTokenClassification(tok, label_pad_token_id=-100))
        t0 = time.time()
        tr.train()
        secs = time.time() - t0
        gold = load_gold_test()
        preds = predict_bio_tags(tr.model, tok, gold, id2label, device=tr.args.device, batch_size=32)
        metrics = evaluate_predictions(gold, preds, labels=SILVER_LABELS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr.model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "gold_metrics.json").write_text(json.dumps(
        {"model": a.model, "n_train": a.n, "epochs": a.epochs, "seconds": round(secs, 1),
         "micro_f1": metrics["micro"]["f1"], "metrics": metrics}, indent=1))
    print(f"saved to {out}; gold micro F1 = {metrics['micro']['f1']:.4f} ({secs / 60:.1f} min)")


if __name__ == "__main__":
    main()
