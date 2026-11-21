"""ラスタ化コマ枠 段1: 登録の前の印字(計画 doc/plan_rasterized_panel_frames_20261120.md)。作者の答えは無い。
群: 陽性(ベクター枠を辺で引いた画)/ 断ち落とし(陰性)/ 名前の候補(コマN・枠型)/ 残り。分位と、頁の中の最上位の層。"""
import csv, hashlib
from collections import defaultdict, Counter
import numpy as np
P = "data/census/q_frame_likeness_layers_20261121.csv"
print("sha256", hashlib.sha256(open(P, "rb").read()).hexdigest()[:16])
rows = list(csv.DictReader(open(P)))
def g(r):
    if r["set"] != "main": return "陽性(ベクター枠)"
    return {"断ち落とし(テンプレート)": "陰性 断ち落とし", "名前の候補(コマN・枠型)": "名前 コマN・枠"}.get(r["cand_cls"], "残り" if not r["cand_cls"] else "名前 その他")
f = lambda x: float(x) if x not in ("", None) else np.nan
print("reason:", Counter(r["reason"] or "測れた" for r in rows))
C = ["long_axis_frac", "long_slant_frac", "n_long_seg", "bbox_area_frac", "n_closed_raw", "n_closed_k15", "stroke_width_p50", "pure_black_frac", "largest_cc_frac", "n_cc"]
G = defaultdict(list)
for r in rows: r["lf"] = f(r["long_axis_frac"]) + f(r["long_slant_frac"]); G[g(r)].append(r)
for k in sorted(G):
    rs = G[k]; print(f"\n### {k}: {len(rs)} 層 / {len({r['page_path'] for r in rs})} 頁  分位 p10/p25/p50/p75/p90")
    for c in C + ["lf"]:
        v = np.array([f(r[c]) if c != "lf" else r["lf"] for r in rs]); v = v[~np.isnan(v)]
        print(f"  {c:18s} " + " / ".join(f"{x:.3g}" for x in np.percentile(v, [10, 25, 50, 75, 90])))
print("\n## 区間ごとの層数: long_frac(軸+斜め) × n_closed_k15>=2")
for k in sorted(G):
    rs = G[k]; out = []
    for a, b in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 9)):
        s = [r for r in rs if a <= r["lf"] < b]; out.append(f"[{a},{b}) {len(s)}({sum(f(r['n_closed_k15'])>=2 for r in s)})")
    print(f"  {k:18s} " + "  ".join(out))

print("\n## 候補の決まり AF1 = lf >= 0.6 かつ n_closed_k15 >= 2 かつ pure_black_frac >= 0.9(main の層)")
af1 = lambda r: r["lf"] >= 0.6 and f(r["n_closed_k15"]) >= 2 and f(r["pure_black_frac"]) >= 0.9
M = [r for r in rows if r["set"] == "main"]
print("  層: " + ", ".join(f"{k} {sum(af1(r) for r in G[k])}/{len(G[k])}" for k in sorted(G)))
pg = defaultdict(lambda: [0, 0, 0])
for r in M:
    p = pg[r["page_path"]]; p[0] += af1(r); p[1] += r["cand_cls"] == "名前の候補(コマN・枠型)"
yr = {}
for r in csv.DictReader(open("data/census/q_frame_likeness_order_20261120.csv")): yr[r["page_path"]] = r["year_label"]
cell = Counter(); cy = defaultdict(Counter)
for p, (a, n, _) in pg.items():
    c = f"AN{'+' if n else '-'} AF1{'+' if a else '-'}"; cell[c] += 1; cy[yr.get(p, '?')][c] += 1
print("  頁のセル(4,531頁):", dict(sorted(cell.items())))
print("  AF1 が1頁に拾う層の数:", Counter(min(a, 4) for a, _, _ in pg.values() if a))
print("  札ごと(AN+AF1+ / AN+AF1- / AN-AF1+ / AN-AF1-):")
for y in sorted(cy): c = cy[y]; print(f"    {y:6s} " + " / ".join(str(c[k]) for k in ("AN+ AF1+", "AN+ AF1-", "AN- AF1+", "AN- AF1-")))
