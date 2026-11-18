"""Q9: 閾値を決める前の印字(登録 doc/q9_effect_lines_registration_20261117.md、追補1・2)。
作者の答えは読まない(IC2 の9層は「印字」だけで、閾値の材料にしない)。
出すもの: 群(set)× 定規の種類 ARk ごとの、線の列の分位。測れなかった層は理由別に数える(規律9)。
"""
import csv, hashlib
from collections import Counter, defaultdict
import numpy as np

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
LS, RK, KN = "data/q9/q9_line_stats_20261118.csv", "data/q9/ruler_kind_layers_20261118.csv", "data/q9/effect_lines_author_answers_20261117.csv"
print(f"sha256 線の列 {sha(LS)} / 定規の種類 {sha(RK)} / 既知9層 {sha(KN)}")
ARK = ("n_Emit", "n_CurveEmit", "n_Parallel", "n_CurveParallel")  # 追補2: 集中線(放射線)・流線(平行線)
rk = {}
for r in csv.DictReader(open(RK)):
    rk[(r["page_path"], r["layer_id"])] = r
rows = list(csv.DictReader(open(LS)))
print(f"線の列 {len(rows)} 行")
drop = Counter((r["set"], r["reason"] or "測れた") for r in rows)
COLS = ["n_seg", "len_p50", "len_p90", "par_frac", "ori_entropy", "conv_frac", "conv_n_long", "seg_len_per_drawn", "pure_black_frac"]
groups = defaultdict(list)
for r in rows:
    if r["reason"]: continue
    k = (r["page_path"], r["layer_id"]); q = rk.get(k)
    ark = "定規なし" if q is None else ("ARk" if any(int(q[c] or 0) for c in ARK) else "定規(他の種類)")
    r["ark"] = ark
    groups[(r["set"].split(":", 1)[1], ark)].append(r)
print("\n## 測れなかった層(set × 理由)")
for (s, why), n in sorted(drop.items()):
    if why != "測れた": print(f"  {s} {why}: {n}")
print("\n## 群 × 定規の種類: 分位 p10 / p50 / p90")
for g in sorted(groups):
    rs = groups[g]; print(f"\n### {g[0]} | {g[1]}: {len(rs)} 層")
    for c in COLS:
        v = np.array([float(r[c]) for r in rs if r[c] != ""])
        if len(v): print(f"  {c:18s} " + " / ".join(f"{x:.3g}" for x in np.percentile(v, [10, 50, 90])))
print("\n## IC2 既知の9層(印字だけ。閾値の材料にしない)")
idx = {(r["page_path"], r["layer_id"]): r for r in rows}
for k in csv.DictReader(open(KN)):
    r = idx.get((k["page_path"], k["layer_id"]))
    if r is None: print(f"  {k['layer_id']} 一覧に無い"); continue
    print(f"  {'/'.join(k['page_path'].split(chr(92))[-3:])} {k['layer_id']} {r.get('ark','(測れず '+r['reason']+')')} | "
          + " ".join(f"{c} {r[c]}" for c in ("n_seg", "len_p50", "par_frac", "conv_frac", "conv_n_long")))
