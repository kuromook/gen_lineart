"""PC06: 小さい枠の門に縦 > 横を足す。登録 doc/pc06_register_tall_gate_20261204.md"""
import csv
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
    x0, y0, x1, y1 = r["bbox"]
    r["tall"] = (y1 - y0) > (x1 - x0)
A = [r for r in rs if r["area"] < GATE and r["excluded"] in ("monologue_under_text", None)]
B = [r for r in A if r["tall"]]
P = lambda g: [r for r in g if r["excluded"] == "monologue_under_text"]
N = lambda g: [r for r in g if r["excluded"] is None]
print("PC06")
for name, g in (("門A area<1M", A), ("門B area<1M かつ h>w", B)):
    p, n = P(g), N(g)
    print(f"  {name}: 正 {len(p)} / 残る {len(n)}  年代 {dict(Counter(r['era'] for r in g))}")
    for k in ("s_text", "s_area"):
        print(f"    AUC {k}: {auc(np.array([r[k] for r in p]), np.array([r[k] for r in n])):.4f}")
dropped = [r for r in P(A) if not r["tall"]]
print(f"\n門B が落とす正: {len(dropped)} / {len(P(A))}  作品 {dict(Counter(r['work'] for r in dropped))}")
print(f"門B が落とす残る: {len(N(A)) - len(N(B))}")
print("\n[作品ごと 門B: 正 / 残る / s_text / s_area]")
for w in sorted({r["work"] for r in P(B)}):
    p = [r for r in P(B) if r["work"] == w]; q = [r for r in N(B) if r["work"] == w]
    print(f"  {w}: {len(p)} / {len(q)}" + ("" if not q else " / " + " / ".join(
        f"{auc(np.array([r[k] for r in p]), np.array([r[k] for r in q])):.3f}" for k in ("s_text", "s_area"))))
prev = {(r["clip"], r["layer_id"]) for r in csv.DictReader(open(ROOT / "results/pc5_top20_20261204/pc5_top20_list.csv"))}
top = sorted(N(B), key=lambda r: -r["s_text"])[:20]
json.dump(top, open(ROOT / "data/pc4/pc6_top20_tall_20261204.json", "w"), ensure_ascii=False)
print("\n[門B 残る 上位20: s_text / h/w / PC05上位20に在る]")
for i, r in enumerate(top, 1):
    x0, y0, x1, y1 = r["bbox"]
    clip = r["page_path"].split("\\")[-1]
    print(f"  {i}: {r['s_text']:.3f} / {(y1-y0)/(x1-x0):.2f} / {'*' if any(r['page_path'].endswith(c) or c.endswith(clip) for c,l in prev if str(l)==str(r['layer_id'])) else ''} {r['work']} {clip} L{r['layer_id']} {r['kname']}")
