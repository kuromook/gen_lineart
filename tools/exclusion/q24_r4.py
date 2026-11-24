"""Q24(登録 doc/q24_u_shape_close_at_maximum_registration_20261124.md)。
R4 = R3u の回転の段で、コの字(角が1辺の両端だけ)を回さず、腕を延ばして最大の所で閉じる。
  ic    : IC1〜IC3
  syn   : 合成の調整の組 R3u / R4(5%)/ 報告 3%・10%
  pages : 作者が判定した頁で R4 が R3u と変わる頁 → 聞き直しの表
"""
import sys, os, json, glob, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q15_switch as S, q16_rotate_join as R, q18_r2 as M, q23_r3 as R3

TOL = 0.05  # 2本の腕の止まった所の差の上限(頁の短辺に対する割合)


def rotate_close4(ink, sw, stats=None, tol=None):
    tol = TOL if tol is None else tol
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy(); k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8); us = []; nrot = 0
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < 0.05 * short: continue
        ys, xs = np.nonzero(lab[sl] == i); ys = ys + sl[0].start; xs = xs + sl[1].start
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)); box = cv2.boxPoints(rect)
        per = np.zeros((h, w), np.uint8); cv2.polylines(per, [np.round(box).astype(np.int32)], True, 1, 1)
        if (cv2.dilate(per, k) > 0)[ys, xs].mean() < M.RECT_IN2: continue
        comp = np.zeros((h, w), np.uint8); comp[ys, xs] = 1; cd = cv2.dilate(comp, k) > 0
        pys, pxs = np.nonzero(per)
        if cd[pys, pxs].mean() < R.RECT_COVER: continue
        fl = R3.corner_flags(box, cd, short)
        if sum(fl) >= R3.MIN_CORNERS:  # 1. 3角以上は回す
            nrot += 1; cx, cy = rect[0]
            x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
            okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h); out[y2[okm], x2[okm]] = True
        elif R3.adjacent_pair(fl):  # 2. コの字は後で閉じる(回した写しが揃ってから)
            a = next(a for a in range(4) if fl[a] and fl[(a + 1) % 4])
            us.append((box, a, xs, ys, cd))
    nclose = nmis = 0; ds = []
    for box, a, xs, ys, cd in us:
        b = (a + 1) % 4; arms = []
        for v, far in ((box[a], box[(a + 3) % 4]), (box[b], box[(b + 1) % 4])):
            u = far - v; L = np.linalg.norm(u); u = u / L
            nrm = np.array([-u[1], u[0]]); P = np.stack([xs, ys], 1) - v
            near = np.abs(P @ nrm) <= sw + 5  # 腕の線の上の墨
            tip = float((P[near] @ u).max()) if near.any() else 0.0
            t = tip; hit = None
            while t < h + w:
                t += 1; x, y = v + u * t; xi, yi = int(round(x)), int(round(y))
                if not (0 <= xi < w and 0 <= yi < h): hit = t - 1; break
                if out[yi, xi] and not cd[yi, xi]: hit = t; break
            arms.append((v, u, tip, hit if hit is not None else t))
        d1, d2 = arms[0][3], arms[1][3]; ds.append(abs(d1 - d2))
        if abs(d1 - d2) > tol * short: nmis += 1; continue
        nclose += 1; ends = []
        for v, u, tip, d in arms:
            p0 = v + u * tip; p1 = v + u * d
            p1 = np.array([np.clip(p1[0], 0, w - 1), np.clip(p1[1], 0, h - 1)]); ends.append(p1)
            o = out.astype(np.uint8); cv2.line(o, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), 1, sw); out = o > 0
        o = out.astype(np.uint8); cv2.line(o, tuple(np.round(ends[0]).astype(int)), tuple(np.round(ends[1]).astype(int)), 1, sw); out = o > 0
    if stats is not None: stats.update(n_rot=nrot, n_u=len(us), n_close=nclose, n_mismatch=nmis, d_diff=[round(x) for x in ds])
    return out


def arm_R4e(img, sw, stats=None, tol=None):
    """R4 の本体: 回した写しだけを証拠から外す(閉じた線は結びと同じく証拠に数える)"""
    ink = img < 128; st = {} if stats is None else stats
    a = rotate_close4(ink, sw, st, tol)
    # 回した写しだけ = a のうち、墨でも閉じた線でもない画素。閉じた線を区別するため、回転だけの版をもう一度作る
    rot_only = rotate_close4(ink, sw, None, tol=-1.0) & ~ink  # tol < 0: コの字は閉じない = 回転だけ
    line = M.join_ends2(a, sw)
    return M.regions(line, sw, evid=line & ~rot_only)


ARM = arm_R4e


def r3u(img, sw): return R3.arm_R3(img, sw, mode="adj")


def ic():
    print("== IC1 R3u = Q23")
    log = json.load(open("data/frames/q23_hearing/arm_log.json")); bad = []
    for r in log:
        p = glob.glob(f"data/frames/q23_hearing/img/{r['q']}_layer.png")
        if not p: continue
        g = cv2.imread(p[0], 0); img = np.where(g < 128, 0, 255).astype(np.uint8)
        if len(r3u(img, Q.stroke_width(img))) != r["n_r3u"]: bad.append(r["q"])
    have = [r for r in log if glob.glob(f"data/frames/q23_hearing/img/{r['q']}_layer.png")]
    print(f"IC1: {len(have) - len(bad)}/{len(have)} 一致 / 外れ {bad}")
    print("== IC2 R4 が R2 の点検を通る")
    orig = M.arm_R2; M.arm_R2 = lambda img, sw, stats=None: ARM(img, sw)
    try: M.ic()
    finally: M.arm_R2 = orig
    import q20_g as G
    G.ARM = lambda i, s, st=None: ARM(i, s); G.ic()
    print("== IC3 手描き")
    H, W = 2048, 1448; x0, y0, x1, y1 = 300, 400, 1100, 1300
    def U(im):
        cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3); cv2.line(im, (x0, y1), (x0 + 560, y1), 0, 3)
    cases = []
    im = np.full((H, W), 255, np.uint8); U(im); cases.append(("(a) 先に何も無い", im, "close"))
    im = np.full((H, W), 255, np.uint8); U(im); cv2.rectangle(im, (x1 + 150, 100), (1400, 1900), 0, 3)  # 追補1: 隣のコマは閉じた長方形(1本の線は延長で頁の端につながる)。頁の幅 1448 で 300px 先は幅 0 になるので 150px 先
    cases.append(("(b) 150px 先に隣のコマ", im, "close"))
    im = np.full((H, W), 255, np.uint8); U(im); cv2.line(im, (x1 + 50, y0 - 100), (x1 + 50, y0 + 100), 0, 3); cv2.line(im, (x1 + 250, y1 - 100), (x1 + 250, y1 + 100), 0, 3)
    cases.append(("(c) 止まる所が 200px 食い違う", im, "mismatch"))
    im = np.full((H, W), 255, np.uint8); cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3); cases.append(("(d) L 字", im, "none"))
    for name, im, want in cases:
        sw = Q.stroke_width(im); st = {}; pred = ARM(im, sw, st)
        got = "close" if st["n_close"] else "mismatch" if st["n_mismatch"] else "none"
        extra = ""
        if pred:
            ys, xs = np.nonzero(pred[0]); extra = f" 区画 x {xs.min()}〜{xs.max()} y {ys.min()}〜{ys.max()}"
        big = [m for m in pred if abs(np.nonzero(m)[1].min() - x0) <= 10]  # コの字の区画(左の辺から始まる)
        ok = got == want and (want != "close" or len(big) >= 1) and (name[:3] != "(b)" or any(x1 + 100 < np.nonzero(m)[1].max() <= x1 + 160 and np.nonzero(m)[1].min() >= x0 - 10 for m in pred))
        print(f"{name}: {st} コマ {len(pred)}{extra} → {'合' if ok else '外れ'}")


def syn_job(r):
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        for k, f in {"R3u": lambda: r3u(img, sw), "R4": lambda: ARM(img, sw), "R4_3%": lambda: ARM(img, sw, tol=0.03), "R4_10%": lambda: ARM(img, sw, tol=0.10)}.items():
            p = f(); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        out.append(row)
    return out


def syn():
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, Q.rows("tune")) for x in ch]
    json.dump(rows, open("data/frames/q24_syn_tune.json", "w"))
    print("合成の調整の組 頁", len({r['q'] for r in rows}))
    for k in ("R3u", "R4", "R4_3%", "R4_10%"):
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:7s} 平均 {np.mean(meds):.4f} d1-3 {np.mean(meds[1:]):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")


def r3u_answers():
    """頁ごとの R3u の答え: Q23 で R3u が変わった頁は Q23 の答え、変わらない頁は R2 の答え"""
    log = json.load(open("data/frames/q23_hearing/arm_log.json")); ans = {}
    for s in ("s1", "s2"):
        for l in open(f"data/frames/q23_hearing/q23_panel_guess_r3_20261124_{s}_answers.jsonl"):
            a = json.loads(l); ans[a["item_id"]] = a["value"]
    out = {}
    for r in log:
        v = r["r2_answer"]
        for x in r.get("rows", []):
            if "R3u" in x["arms"]: v = ans[x["id"]]
        out[r["q"]] = v
    return out


def pages_job(t):
    q, lp, pp, v, src = t
    g = cv2.imread(lp, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img); st = {}
    pu = r3u(img, sw); p4 = ARM(img, sw, st)
    return q, lp, pp, pu, p4, st


def pages():
    base = r3u_answers(); J = [j for j in R3.judged()]
    EX = {"integrated", "unusable", "__none__", "not_frame"}
    keep = [j for j in J if base[j[0]] not in EX]
    print("作者が判定した頁", len(J), "/ 頁の答えで外す", len(J) - len(keep), [j[0] for j in J if base[j[0]] in EX])
    with Pool(8) as p: res = p.map(pages_job, keep)
    OUT = "data/frames/q24_hearing/"; os.makedirs(OUT + "img", exist_ok=True); items, log = [], []
    for q, lp, pp, pu, p4, st in res:
        ch = not M.same(pu, p4)
        log.append({"q": q, "r3u_answer": base[q], "n_r3u": len(pu), "n_r4": len(p4), "changed": ch, **{k: v for k, v in st.items() if k != "d_diff"}})
        if not ch: continue
        g = cv2.imread(lp, 0); shutil.copy(pp, OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        cv2.imwrite(OUT + f"img/{q}_r4.png", S.overlay(g, p4))
        items.append({"id": q, "images": [
            {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
            {"id": "pred", "src": f"img/{q}_r4.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
        print(q, "R3u の答え", base[q], "コマ", len(pu), "→", len(p4), "閉じた", st["n_close"], "食い違い", st["n_mismatch"])
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("変わった頁", len(items), "/ 閉じたコの字の計", sum(r["n_close"] for r in log), "/ 食い違いで閉じない計", sum(r["n_mismatch"] for r in log))
    random.Random(20261124).shuffle(items)
    ses = [items] if len(items) <= 20 else [items[0::2], items[1::2]]
    for i, its in enumerate(ses, 1):
        sfx = "" if len(ses) == 1 else f"_s{i}"
        spec = json.load(open("data/frames/q22_hearing/questions.json"))
        spec.update(interview_id=f"q24_panel_guess_r4_20261124{sfx}", page_title=f"推し量ったコマ Q24{sfx}",
                    question="色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(前に答えた頁を、直したやり方でもう一度)",
                    decides="コの字の破片を、最後の辺を一番遠い所で閉じるやり方が効いたかが決まる", items=its)
        json.dump(spec, open(OUT + f"questions{sfx}.json", "w"), ensure_ascii=False, indent=1)
        print(f"表{sfx}: {len(its)} 行")


if __name__ == "__main__":
    {"ic": ic, "syn": syn, "pages": pages}[sys.argv[1]]()
