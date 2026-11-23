"""Q20 作る段: G の案を合成の調整の組(本当の多角形)で比べる。点検の組は開かない。出力 data/frames/q20_variants_tune.json"""
import sys, os, json
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q18_r2 as M, q20_g as G

VARS = {
    "R2": lambda img, sw: M.arm_R2(img, sw),
    "R2f": lambda img, sw: G.arm_R2f(img, sw),
    "G6_rep_fill": lambda img, sw: run(img, sw, True, 0.5),
    "G6_fill": lambda img, sw: run(img, sw, False, 0.7),
    "G6_split": lambda img, sw: run(img, sw, False, 9.0),
    "G6_fill05": lambda img, sw: run(img, sw, False, 0.5),
}
# 引数で案を選ぶ(追補4: G6_fill05 だけを足して測った。前の5案の出力は q20_variants_tune.json)
SEL = sys.argv[1:] or list(VARS)
VARS = {k: VARS[k] for k in SEL}
TAG = "" if not sys.argv[1:] else "_" + "_".join(SEL)


def run(img, sw, rep, fe):
    G.OPT6["replace"] = rep; G.OPT6["fill_edge"] = fe
    return G.arm_G6(img, sw)


def job(r):
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        for k, f in VARS.items():
            p = f(img, sw); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        out.append(row)
    return out


if __name__ == "__main__":
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(job, Q.rows("tune")) for x in ch]
    json.dump(rows, open(f"data/frames/q20_variants_tune{TAG}.json", "w"))
    for k in VARS:
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:12s} 平均 {np.mean(meds):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")
