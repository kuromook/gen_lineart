"""PC05: 小さい枠に絞ってから「字しかない」を並べる。登録 doc/pc05_register_small_boxes_text_only_20261204.md"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc4_text_only_preview import auc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GATE = 1_000_000

rs = [json.loads(l) for l in open(ROOT / "data/pc4/pc4_text_only_preview_20261204.jsonl")]
for r in rs:
    r["s_text_notone"] = 1 - r["big_diag_ratio"]
g = [r for r in rs if r["area"] < GATE]
pos = [r for r in g if r["excluded"] == "monologue_under_text"]
neg = [r for r in g if r["excluded"] is None]
print(f"PC05 門 area < {GATE:,}: 正 {len(pos)} / 残る {len(neg)}(門の外: 正 {sum(r['excluded']=='monologue_under_text' for r in rs)-len(pos)} / 残る {sum(r['excluded'] is None for r in rs)-len(neg)})")
print("  年代(門の中):", Counter(r["era"] for r in pos + neg))
for k, note in (("s_text", "主の腕"), ("s_text_notone", "結果を見た後に足した腕(探索)"), ("s_area", "帰無")):
    print(f"  AUC {k}: {auc(np.array([r[k] for r in pos]), np.array([r[k] for r in neg])):.4f}  ({note})")
print("  AUC 乱数: 0.5")
print("\n[作品ごと: 正 / 残る / s_text / s_text_notone / s_area]")
for w in sorted({r["work"] for r in pos}):
    p = [r for r in pos if r["work"] == w]
    q = [r for r in neg if r["work"] == w]
    if q:
        print(f"  {w}: {len(p)} / {len(q)} / " + " / ".join(
            f"{auc(np.array([r[k] for r in p]), np.array([r[k] for r in q])):.3f}" for k in ("s_text", "s_text_notone", "s_area")))
    else:
        print(f"  {w}: {len(p)} / 0 / —")
print("\n[正の無い作品の残る行(門の中)]", Counter(r["work"] for r in neg if r["work"] not in {x['work'] for x in pos}).most_common(12))
