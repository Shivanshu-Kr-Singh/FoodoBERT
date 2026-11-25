"""Re-run only the SHACL check of the Week 13 loop (no training), after forward graphs follow the shapes."""
import json
from pathlib import Path

from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.pipeline import loop

d = "models/foodobert_v1_ner_small"
tok = AutoTokenizer.from_pretrained(d)
m = AutoModelForTokenClassification.from_pretrained(d)
id2 = {int(k): v for k, v in m.config.id2label.items()}
pool = loop.load_pool(2000, 0)
tg = loop.predict_tagged(m, tok, pool, id2, "cpu")
r = loop.shacl_check(pool, tg)
print(json.dumps(r, indent=1))
Path("reports/week13_shacl_recheck.json").write_text(json.dumps(r, indent=1))
