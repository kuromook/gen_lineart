"""Q14(登録 doc/q14_panel_region_realistic_cuts_registration_20261123.md、追補1)。
使い方: q14_panels.py ic3 | tune | check E' TAU'
Q13 の器具(q13_panels)の材料・腕・値をそのまま使い、削り方 d0〜d3 と腕 F3 だけ足す。出力 data/frames/q14_*"""
import csv, sys, os, json, hashlib
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q

DB = "data/census/q13b_popout_art_20261123/"
CUTS = ("d0", "d1", "d2", "d3")
ARMS = ("B0", "B1", "F1", "F2", "F3")
F2_FIXED = (1.0, 0.7)


def load_b(q, k):
    p = f"{DB}{q}_{k}.png"
    return cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 0 if os.path.exists(p) else None


def cut(fr, q, kind):
    """削った画と、消えた枠の墨の割合。数えない頁は None"""
    art = load_b(q, "art_out"); ov = load_b(q, "over_out"); tx = load_b(q, "text_out")
    m1 = cv2.dilate(art.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 if art is not None else None
    m2 = None
    for x in (ov, tx):
        if x is not None:
            d = cv2.dilate(x.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            m2 = d if m2 is None else (m2 | d)
    if kind == "d0": m = np.zeros(fr.shape, bool)
    elif kind == "d1": m = m1
    elif kind == "d2": m = m2
    else: m = (m1 | m2) if (m1 is not None and m2 is not None) else None
    if m is None: return None, None
    ink = fr < 128
    img = fr.copy(); img[m] = 255
    return img, float((ink & m).sum() / max(ink.sum(), 1))


def arm_F3(img, E, tau, f1=None):
    if f1 is None: f1 = Q.arm_F1(img)
    img2 = img.copy()
    for m in f1: img2[m] = 0  # F1 の領域を墨で塗る(追補1)
    add = []
    for m in Q.arm_F2(img2, E, tau):
        filled = Q.ndimage.binary_fill_holes(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if any((filled & f).any() for f in f1): continue  # 余白とノドの網(F1 の領域を囲む)。追補2
        add.append(m)
    return list(f1) + add


def page_job(args):
    r, mode, grid = args
    fr, _, polys = Q.load_page(r)
    truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in CUTS:
        img, lost = cut(fr, r["q"], ck)
        if img is None:
            out.append({"q": r["q"], "cut": ck, "arm": "-", "skip": "その型の画なし"}); continue
        f1 = Q.arm_F1(img)
        if mode == "tune":
            for E in grid["E"]:
                for tau in grid["tau"]:
                    v, nc = Q.page_value(truth, Q.grow(arm_F3(img, E, tau, f1), sw))
                    out.append({"q": r["q"], "cut": ck, "arm": f"F3 E{E} t{tau}", "v": v, "n_ok": nc})
        else:
            E, tau = grid
            for a in ARMS:
                if a == "B0": pred = Q.arm_B0(img)
                elif a == "B1": pred = Q.arm_B1(img)
                elif a == "F1": pred = Q.grow(f1, sw)
                elif a == "F2": pred = Q.grow(Q.arm_F2(img, *F2_FIXED), sw)
                else: pred = Q.grow(arm_F3(img, E, tau, f1), sw)
                v, nc = Q.page_value(truth, pred)
                out.append({"q": r["q"], "cut": ck, "arm": a, "v": v, "n_ok": nc, "n_true": len(truth), "n_pred": len(pred),
                            "year": r["year_label"], "lost": lost, "n_f1": len(f1)})
    return out


def ic3():
    h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
    rects = [(60, 60, 1388, 700), (60, 740, 700, 1400), (740, 740, 1388, 1400), (60, 1440, 700, 1988), (740, 1440, 1388, 1988)]
    polys = []
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
        polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    truth = Q.truth_masks(polys, img.shape); sw = Q.stroke_width(img)
    for E, tau in ((0.05, 0.3), (1.0, 0.7), (1.0, 0.3), (0.05, 0.7)):
        pred = Q.grow(arm_F3(img, E, tau), sw)
        v, nc = Q.page_value(truth, pred)
        T = np.array([t.ravel() for t in truth]); P = np.array([p.ravel() for p in pred])
        inter = T.astype(float) @ P.T.astype(float); iou = inter / (T.sum(1)[:, None] + P.sum(1)[None] - inter)
        rr, cc = Q.linear_sum_assignment(-iou)
        ok = len(pred) == 5 and iou[rr, cc].min() >= 0.99
        print(f"IC3 F3 E{E} t{tau}: 推し量り {len(pred)} / 最小 IoU {iou[rr, cc].min():.4f} → {'合' if ok else '外れ'}")


def main():
    mode = sys.argv[1]
    print("sha256", Q.PAGES.split("/")[-1], hashlib.sha256(open(Q.PAGES, "rb").read()).hexdigest()[:16])
    if mode == "ic3": return ic3()
    if mode == "tune":
        grid = {"E": (0.05, 0.1, 0.2, 0.4, 1.0), "tau": (0.3, 0.4, 0.5, 0.6, 0.7)}; R = Q.rows("tune")
    else:
        grid = (float(sys.argv[2]), float(sys.argv[3])); R = Q.rows("check")
    out_path = f"data/frames/q14_{mode}_rows.jsonl"
    print(f"{mode}: 頁 {len(R)}")
    with Pool(8) as pool:
        res = [x for ch in pool.imap_unordered(page_job, [(r, mode, grid) for r in R]) for x in ch]
    with open(out_path, "w") as f:
        for x in res: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("書いた", out_path, len(res))


if __name__ == "__main__":
    main()
