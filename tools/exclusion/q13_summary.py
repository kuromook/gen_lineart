"""Q13 の印字。`tune`: F2 の格子から追補3の決まりで (E, τ) を選ぶ。`check`: 腕 × 削り方、札ごと、IC2・C1。
出力は標準出力(data/frames/q13_*_print.txt へ tee する)。"""
import json, sys
from collections import defaultdict, Counter
import numpy as np

mode = sys.argv[1]
rows = [json.loads(l) for l in open(f"data/frames/q13_{mode}_rows.jsonl")]
skips = Counter((r["cut"], r["skip"]) for r in rows if "skip" in r)
rows = [r for r in rows if "skip" not in r]
print("作れなかった削り方(頁):", dict(skips) or 0)
CUTS = ("c0", "c1", "c2", "c3", "c4")
q = lambda v: (np.median(v), np.percentile(v, 25))

if mode == "tune":
    g = defaultdict(lambda: defaultdict(list))
    for r in rows: g[r["arm"]][r["cut"]].append(r["v"])
    res = []
    for arm, d in g.items():
        meds = [np.median(d[c]) for c in CUTS]
        E = float(arm.split()[1][1:]); t = float(arm.split()[2][1:])
        res.append((np.mean(meds), -E, t, arm, meds))
    res.sort(reverse=True)
    print("| 組 | 平均 | " + " | ".join(CUTS) + " |")
    for m, _, _, arm, meds in res:
        print(f"| {arm} | {m:.4f} | " + " | ".join(f"{x:.3f}" for x in meds) + " |")
    print("\n選んだ組(追補3の決まり):", res[0][3])
else:
    g = defaultdict(list); gy = defaultdict(list); nc = defaultdict(list); over = defaultdict(int)
    for r in rows:
        g[(r["arm"], r["cut"])].append(r["v"]); gy[(r["arm"], r["cut"], r["year"])].append(r["v"]); nc[(r["arm"], r["cut"])].append(r["n_ok"])
        if r["n_pred"] > r["n_true"]: over[(r["arm"], r["cut"])] += 1
    ARMS = ("B0", "B1", "F1", "F2")
    print("\n## 頁の値の中央値(25% 点)[コマの数が合った頁の割合] {頁数}")
    print("| 削り方 | " + " | ".join(ARMS) + " |")
    for c in CUTS:
        print(f"| {c} | " + " | ".join(f"{q(g[(a, c)])[0]:.3f} ({q(g[(a, c)])[1]:.3f}) [{np.mean(nc[(a, c)]):.2f}] {{{len(g[(a, c)])}}}" for a in ARMS) + " |")
    f1c0 = np.median(g[("F1", "c0")])
    print(f"\nIC2(c0 の F1 の中央値 ≥ 0.95): {f1c0:.3f} → {'合' if f1c0 >= 0.95 else '外れ(何も読まない)'}")
    ok = {}
    for c in ("c1", "c2", "c3", "c4"):
        m = {a: np.median(g[(a, c)]) for a in ARMS}
        ok[c] = m["F2"] > max(m["F1"], m["B1"], m["B0"])
    c0ok = np.median(g[("F2", "c0")]) >= f1c0 - 0.02
    print("C1: " + " / ".join(f"{c} {'満たす' if v else '満たさない'}" for c, v in ok.items()) + f" / c0 の条件(F2 ≥ F1 − 0.02) {'満たす' if c0ok else '満たさない'}")
    print("C2(報告): 推し量りのコマが本当より多い頁 " + " / ".join(f"{c} F2 {over[('F2', c)]}" for c in CUTS))
    print("\n## 札ごと(中央値、頁数)")
    years = sorted({k[2] for k in gy})
    for c in CUTS:
        print(f"### {c}")
        for y in years:
            print(f"  {y}: " + " / ".join(f"{a} {np.median(gy[(a, c, y)]):.3f}" for a in ARMS if gy[(a, c, y)]) + f"  (頁 {len(gy[('F1', c, y)])})")
