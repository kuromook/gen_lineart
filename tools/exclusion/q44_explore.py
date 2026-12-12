"""Q44 前段の探索(doc/q44_effect_vs_kakimoji_exploration_note_20261212.md)。見た後の線、棒ではない。
印字 data/q44/q44_explore_print_20261212.txt"""
import csv, collections, random, numpy as np, os
os.makedirs("data/q44", exist_ok=True)
L = list(csv.DictReader(open("data/census/q43_labels_20261211/q_effect_author_panel_labels_v2_20261211.csv")))
S = {}
for f in ["data/census/q42_panel_stats_20261211/q42_panel_stats_v1_20261211.csv", "data/census/q43_panel_stats_20261211/q43_panel_stats_v1_20261211.csv"]:
    for r in csv.DictReader(open(f)): S[(r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])] = r
fl = lambda x: float(x) if x not in ("", None) else np.nan
F = {"edge_touch_frac": lambda s: fl(s["edge_touch_frac"]), "ink_bbox_frac": lambda s: fl(s["ink_bbox_frac"]),
     "straight_frac_w": lambda s: fl(s["straight_frac_w"]), "orient_coherence": lambda s: fl(s["orient_coherence"]),
     "coherent_px/ink_in": lambda s: fl(s["n_coherent_px"]) / fl(s["n_ink_in"]), "converge_score": lambda s: fl(s["converge_score"]),
     "converge-baseline": lambda s: fl(s["converge_score"]) - fl(s["converge_baseline"]),
     "pure_black/ink_in": lambda s: fl(s["n_pure_black_in"]) / fl(s["n_ink_in"]), "n_comp_ge400_in": lambda s: fl(s["n_comp_ge400_in"]),
     "ink_in/panel_area": lambda s: fl(s["n_ink_in"]) / fl(s["panel_area"]), "ink_in/ink_layer": lambda s: fl(s["n_ink_in"]) / fl(s["n_ink_layer"])}
work = lambda p: p.split("\\")[3]; year = lambda p: p.split("\\")[2]
era = lambda p: "2020〜" if year(p)[:4] >= "2020" else "〜2019"
drop = collections.Counter(); X = []
for r in L:
    lab = r["author_label"]
    if lab not in ("効果線", "描き文字・動きの線"): drop[lab] += 1; continue
    s = S[(r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])]
    X.append(dict(y=int(lab == "効果線"), w=work(r["page_path"]), e=era(r["page_path"]), reg=r["registration"], **{k: f(s) for k, f in F.items()}))
print("## 材料", len(L), "行 → 比べる", len(X), "(効果線", sum(x["y"] for x in X), "/ 描き文字", sum(1 - x["y"] for x in X), ") 外した:", dict(drop))
print("作品の数: 効果線", len({x["w"] for x in X if x["y"]}), "/ 描き文字", len({x["w"] for x in X if not x["y"]}), "/ 両方を持つ作品", len({x["w"] for x in X if x["y"]} & {x["w"] for x in X if not x["y"]}))
for e in ("〜2019", "2020〜"): print(" ", e, "効果線", sum(x["y"] for x in X if x["e"] == e), "描き文字", sum(1 - x["y"] for x in X if x["e"] == e))
def auc(v, y):
    v, y = np.asarray(v, float), np.asarray(y); ok = ~np.isnan(v); v, y = v[ok], y[ok]
    p, n = v[y == 1], v[y == 0]
    if len(p) == 0 or len(n) == 0: return np.nan
    return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
def best(v, y):
    v, y = np.asarray(v, float), np.asarray(y); bb = (0, None, None)
    for t in np.unique(v[~np.isnan(v)]):
        for sg in (1, -1):
            pr = (sg * v >= sg * t)
            tp = (pr & (y == 1)).sum() / max((y == 1).sum(), 1); tn = (~pr & (y == 0)).sum() / max((y == 0).sum(), 1)
            if (tp + tn) / 2 > bb[0]: bb = ((tp + tn) / 2, t, sg)
    return bb
def lowo(k):
    ws = sorted({x["w"] for x in X}); pr = {}
    for w in ws:
        tr = [x for x in X if x["w"] != w]; _, t, sg = best([x[k] for x in tr], [x["y"] for x in tr])
        for i, x in enumerate(X):
            if x["w"] == w: pr[i] = sg * x[k] >= sg * t
    y = np.array([x["y"] for x in X]); p = np.array([pr[i] for i in range(len(X))])
    return ((p & (y == 1)).sum() / (y == 1).sum() + (~p & (y == 0)).sum() / (y == 0).sum()) / 2
rng = random.Random(20261212); byw = collections.defaultdict(list)
for i, x in enumerate(X): byw[x["w"]].append(i)
y0 = [x["y"] for x in X]
print("\n## 列ごと(AUC は効果線が大きい向き。|AUC−.5| が大きい順)。best = 見た後の1本の線(上界)/ LOWO = 作品を1つ抜いて選び直した線")
print("帰無値 = 札を作品の中で並べ替えた 1,000回の |AUC−.5| の 95 パーセンタイル(列ごと)")
res = []
for k in F:
    v = [x[k] for x in X]; a = auc(v, y0)
    null = []
    for _ in range(1000):
        yy = y0[:]
        for w, idx in byw.items():
            lab = [y0[i] for i in idx]; rng.shuffle(lab)
            for i, l in zip(idx, lab): yy[i] = l
        null.append(abs(auc(v, yy) - .5))
    b, t, sg = best(v, y0)
    ae = {e: auc([x[k] for x in X if x["e"] == e], [x["y"] for x in X if x["e"] == e]) for e in ("〜2019", "2020〜")}
    res.append((abs(a - .5), k, a, np.percentile(null, 95), b, t, sg, lowo(k), ae, sum(np.isnan(v))))
for _, k, a, nl, b, t, sg, lw, ae, nn in sorted(res, reverse=True):
    print(f"{k:20s} AUC {a:.3f}(帰無 |·−.5| 95% {nl:.3f}{' 超える' if abs(a-.5) > nl else ''})  best {b:.3f} @ {'≥' if sg>0 else '≤'}{t:.4g}  LOWO {lw:.3f}  時期 〜2019 {ae['〜2019']:.3f} / 2020〜 {ae['2020〜']:.3f}  欠け {nn}")
