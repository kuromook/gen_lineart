"""Q14 の印字。`tune`: F3 の格子から登録の決まりで (E', τ') を選ぶ。`check`: 腕 × 削り方、札ごと、IC2・C1・C2・NC。"""
import json, sys
from collections import defaultdict, Counter
import numpy as np

mode = sys.argv[1]
rows = [json.loads(l) for l in open(f"data/frames/q14_{mode}_rows.jsonl")]
skips = Counter((r["cut"], r["skip"]) for r in rows if "skip" in r)
rows = [r for r in rows if "skip" not in r]
print("数えなかった頁(型, 理由):", dict(skips) or 0)
CUTS = ("d0", "d1", "d2", "d3")
q = lambda v: (np.median(v), np.percentile(v, 25))

if mode == "tune":
    g = defaultdict(lambda: defaultdict(list))
    for r in rows: g[r["arm"]][r["cut"]].append(r["v"])
    res = []
    for arm, d in g.items():
        meds = [np.median(d[c]) for c in CUTS]
        E = float(arm.split()[1][1:]); t = float(arm.split()[2][1:])
        res.append((np.mean(meds), -E, t, arm, meds, [len(d[c]) for c in CUTS]))
    res.sort(reverse=True)
    print("| 組 | 平均 | " + " | ".join(CUTS) + " |")
    for m, _, _, arm, meds, ns in res:
        print(f"| {arm} | {m:.4f} | " + " | ".join(f"{x:.3f}" for x in meds) + " |")
    print("頁数", dict(zip(CUTS, res[0][5])))
    print("\n選んだ組(登録の決まり):", res[0][3])
else:
    ARMS = ("B0", "B1", "F1", "F2", "F3")
    g = defaultdict(list); gy = defaultdict(list); nc = defaultdict(list); over = Counter(); under = Counter()
    lost = defaultdict(list); f1ge2 = defaultdict(list)
    for r in rows:
        k = (r["arm"], r["cut"])
        g[k].append(r["v"]); gy[(r["arm"], r["cut"], r["year"])].append(r["v"]); nc[k].append(r["n_ok"])
        if r["n_pred"] > r["n_true"]: over[k] += 1
        if r["n_pred"] < r["n_true"]: under[k] += 1
        if r["arm"] == "F1": lost[r["cut"]].append(r["lost"]); f1ge2[r["cut"]].append(r["n_f1"] >= 2)
    print("\n## 頁の値の中央値(25% 点)[コマの数が合った頁の割合] {頁数}")
    print("| 削り方 | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for c in CUTS:
        print(f"| {c} | " + " | ".join(f"{q(g[(a, c)])[0]:.3f} ({q(g[(a, c)])[1]:.3f}) [{np.mean(nc[(a, c)]):.2f}] {{{len(g[(a, c)])}}}" for a in ARMS) + " |")
    f1d0 = np.median(g[("F1", "d0")])
    print(f"\nIC2(d0 の F1 の中央値 = Q13 c0 の 0.995): {f1d0:.3f} → {'合' if abs(f1d0 - 0.995) < 0.0005 else '外れ(何も読まない)'}")
    ok = {}
    for c in ("d1", "d2", "d3"):
        m = {a: np.median(g[(a, c)]) for a in ARMS}
        ok[c] = m["F3"] > max(m["F1"], m["F2"], m["B1"], m["B0"])
    d0ok = np.median(g[("F3", "d0")]) >= f1d0 - 0.02
    print("C1: " + " / ".join(f"{c} {'満たす' if v else '満たさない'}" for c, v in ok.items()) + f" / d0 の条件(F3 ≥ F1 − 0.02) {'満たす' if d0ok else '満たさない'}")
    print("C2(報告): 消えた枠の墨の割合 中央値(25%点/75%点): " + " / ".join(f"{c} {np.median(lost[c]):.3f} ({np.percentile(lost[c], 25):.3f}/{np.percentile(lost[c], 75):.3f})" for c in CUTS))
    print("C2(報告): F1 の閉じた領域が2以上残った頁の割合: " + " / ".join(f"{c} {np.mean(f1ge2[c]):.2f} ({sum(f1ge2[c])}/{len(f1ge2[c])})" for c in CUTS) + "(作者の頁 5/10)")
    print("NC1: d0 で推し量りが本当より多い頁 F1 %d / F3 %d" % (over[("F1", "d0")], over[("F3", "d0")]))
    print("NC2: d2 で推し量りが本当より多い頁 F2 %d / F3 %d" % (over[("F2", "d2")], over[("F3", "d2")]))
    print("少ない頁(F3): " + " / ".join(f"{c} {under[('F3', c)]}" for c in CUTS))
    print("\n## 札ごと(中央値、頁数)")
    years = sorted({k[2] for k in gy})
    for c in CUTS:
        print(f"### {c}")
        for y in years:
            if gy[("F1", c, y)]:
                print(f"  {y}: " + " / ".join(f"{a} {np.median(gy[(a, c, y)]):.3f}" for a in ARMS) + f"  (頁 {len(gy[('F1', c, y)])})")
