"""PC12: 2023b 以降の門と線引きを 2023b 以降の正(mayer 除く)から決め直す。登録 doc/pc12_register_2023b_gate_20261205.md"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
rs = [json.loads(l) for f in ("data/pc4/pc4_text_only_preview_20261204.jsonl", "data/pc8/pc8_previews_order2_20261205.jsonl") for l in open(ROOT / f)]
e = [r for r in rs if r["era"] == "2023b+"]
tally = Counter()
pos_all = [r for r in e if r["excluded"] == "monologue_under_text"]
pos = [r for r in pos_all if r["work"] != "mayer"]
tally["positives excluded: mayer special (author 12-05)"] = len(pos_all) - len(pos)
A = max(r["area"] for r in pos)
t23 = float(np.percentile([r["s_text"] for r in pos], 10))
uniq = {(r["page_path"].split("\\")[-1], r["layer_id"], tuple(r["bbox"])) for r in pos}
print(f"PC12  正 {len(pos)}(重複を除いた形 {len(uniq)})/ mayer 特例 {tally['positives excluded: mayer special (author 12-05)']}")
print(f"  A = {A:,}  t23 = {t23:.4f}")
tall = lambda r: (r["bbox"][3] - r["bbox"][1]) > (r["bbox"][2] - r["bbox"][0])
print(f"  正の再現(標本内、棒にしない): {sum(r['area'] < A + 1 and tall(r) and r['s_text'] >= t23 for r in pos)} / {len(pos)}")
out = []
for r in e:
    if r["excluded"] is not None:
        tally[f"not guessed: excluded={r['excluded']}"] += 1; continue
    if r["area"] > A:
        tally["not guessed: area>A"] += 1; continue
    if not tall(r):
        tally["not guessed: wide"] += 1; continue
    tally["in gate"] += 1
    if r["s_text"] < t23:
        tally["not guessed: s_text<t23"] += 1; continue
    r["guess23"] = "empty_box_guess_v1_2023b" if r["n_ink_comp"] == 0 else "monologue_guess_v1_2023b"
    tally[r["guess23"]] += 1
    out.append(r)
for k in sorted(tally):
    print(f"    {k}: {tally[k]}")
print("  推し 作品ごと:", dict(Counter((r["guess23"], r["work"]) for r in out)))
text = sorted([r for r in out if r["guess23"] == "monologue_guess_v1_2023b"], key=lambda r: r["s_text"])[:20]
below = sorted([r for r in e if r["excluded"] is None and r["area"] <= A and tall(r) and r["s_text"] < t23], key=lambda r: -r["s_text"])[:20 - len(text)]
json.dump({"A": A, "t23": t23, "show_guess": text, "show_below": below}, open(ROOT / "data/pc8/pc12_show_20261205.json", "w"), ensure_ascii=False)
print(f"  見せる: 推し {len(text)} + t23 未満 {len(below)}")
