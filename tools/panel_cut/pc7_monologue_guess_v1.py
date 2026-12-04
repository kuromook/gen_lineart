"""PC07: モノローグの推しの列 v1。登録 doc/pc07_register_monologue_guess_v1_20261204.md"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GATE = 1_000_000
rs = [json.loads(l) for l in open(ROOT / "data/pc4/pc4_text_only_preview_20261204.jsonl")]
ruled = {(r["page_path"], r["layer_id"], r["comp_idx"]) for r in json.load(open(ROOT / "data/pc4/pc6_top20_tall_20261204.json"))}
for r in rs:
    x0, y0, x1, y1 = r["bbox"]
    r["tall"] = (y1 - y0) > (x1 - x0)
    r["inB"] = r["area"] < GATE and r["tall"]
    r["ruled_pc06"] = (r["page_path"], r["layer_id"], r["comp_idx"]) in ruled
pos = [r for r in rs if r["inB"] and r["excluded"] == "monologue_under_text"]
t = float(np.percentile([r["s_text"] for r in pos], 10))
print(f"PC07  t = 門B の正 {len(pos)} の s_text 10% 分位 = {t:.4f}")
if t <= 0:
    raise SystemExit("t <= 0: 登録どおり止める")
print(f"  正の再現(実): {sum(r['s_text'] >= t for r in pos)} / {len(pos)}")
r20 = [r for r in rs if r["ruled_pc06"]]
print(f"  PC06 上位20(作者の裁定)の再現: {sum(r['s_text'] >= t for r in r20)} / {len(r20)}  (棒 >= 18)")
tally, out = Counter(), []
for r in rs:
    if r["excluded"] is not None:
        tally[f"not guessed: excluded={r['excluded']}"] += 1; continue
    if r["ruled_pc06"]:
        tally["author ruled pc06"] += 1; how = "monologue_author_pc06"
    elif r["area"] >= GATE:
        tally["not guessed: area>=1M"] += 1; continue
    elif not r["tall"]:
        tally["not guessed: wide (h<=w)"] += 1; continue
    elif r["s_text"] < t:
        tally["not guessed: s_text<t"] += 1; continue
    else:
        tally["guessed"] += 1; how = "monologue_guess_v1"
    out.append({k: r[k] for k in ("page_path", "layer_id", "comp_idx", "bbox", "area", "work", "era", "kname", "s_text")} | {"how": how, "t": t})
for k in sorted(tally):
    print(f"    {k}: {tally[k]}")
g = [o for o in out if o["how"] == "monologue_guess_v1"]
print("  推し 作品ごと:", dict(Counter(o["work"] for o in g)), " 年代:", dict(Counter(o["era"] for o in g)))
(ROOT / "data/pc7").mkdir(exist_ok=True)
with open(ROOT / "data/pc7/monologue_guess_v1_20261204.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
cand = sorted([r for r in rs if r["inB"] and r["excluded"] is None and not r["ruled_pc06"]], key=lambda r: -r["s_text"])
above = [r for r in cand if r["s_text"] >= t][-10:]
below = [r for r in cand if r["s_text"] < t][:10]
json.dump(above + below, open(ROOT / "data/pc7/boundary20_20261204.json", "w"), ensure_ascii=False)
print(f"\n[境目: 上 {len(above)} / 下 {len(below)}]")
for r in above + below:
    print(f"  {'上' if r['s_text'] >= t else '下'} {r['s_text']:.3f} {r['work']} {r['page_path'].split(chr(92))[-1]} L{r['layer_id']} {r['kname']} tone={r['tone']:.2f}")
