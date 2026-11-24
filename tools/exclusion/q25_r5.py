"""Q25(登録 doc/q25_u_continuing_arms_not_rotated_registration_20261124.md)。
R5 = R3u のうち、2本の腕がどちらも同じ向きの線に続くコの字は回さない。
  ic    : IC1〜IC4
  syn   : 合成の調整の組 R3u / R5
  pages : 作者が判定した頁で R5 が R3u と変わる頁 → 聞き直しの表
"""
import sys, os, json, glob, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q15_switch as S, q16_rotate_join as R, q18_r2 as M, q23_r3 as R3, q24_r4 as R4

REACH, SEG, CONT = 0.60, 40, 0.8


def arm_continues(ink, cd, v, u, tip, short):
    h, w = ink.shape
    for t in range(int(tip) + 1, int(tip) + 1 + int(REACH * short)):
        x, y = v + u * t; xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h): return False
        if ink[yi, xi] and not cd[yi, xi]:
            seg = []
            for s in range(t, t + SEG):
                xx, yy = v + u * s; a, b = int(round(xx)), int(round(yy))
                seg.append(bool(ink[b, a]) if 0 <= a < w and 0 <= b < h else False)
            return float(np.mean(seg)) >= CONT
    return False


def rotate_rects5(ink, sw, stats=None):
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy(); k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8); nrot = nskip = 0; skipped = []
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
        if not R3.adjacent_pair(fl): continue  # R3u と同じ: 1辺の両端に角が無ければ回さない
        if sum(fl) < R3.MIN_CORNERS:  # コの字: 2本の腕がどちらも続くなら回さない
            a = next(a for a in range(4) if fl[a] and fl[(a + 1) % 4]); b = (a + 1) % 4; cont = []
            for v, far in ((box[a], box[(a + 3) % 4]), (box[b], box[(b + 1) % 4])):
                u = far - v; u = u / np.linalg.norm(u); nrm = np.array([-u[1], u[0]]); P = np.stack([xs, ys], 1) - v
                near = np.abs(P @ nrm) <= sw + 5; tip = float((P[near] @ u).max()) if near.any() else 0.0
                cont.append(arm_continues(ink, cd, v, u, tip, short))
            if all(cont): nskip += 1; skipped.append(i); continue
        nrot += 1; cx, cy = rect[0]
        x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
        okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h); out[y2[okm], x2[okm]] = True
    if stats is not None: stats.update(n_rot=nrot, n_skip=nskip, skipped=skipped)
    return out


def arm_R5(img, sw, stats=None):
    ink = img < 128
    a = rotate_rects5(ink, sw, stats)
    line = M.join_ends2(a, sw)
    return M.regions(line, sw, evid=line & ~(a & ~ink))


def r3u(img, sw): return R3.arm_R3(img, sw, mode="adj")


def ic():
    print("== IC1 R3u = Q23")
    log = json.load(open("data/frames/q23_hearing/arm_log.json")); bad = []; have = 0
    for r in log:
        p = f"data/frames/q23_hearing/img/{r['q']}_layer.png"
        if not os.path.exists(p): continue
        have += 1; g = cv2.imread(p, 0); img = np.where(g < 128, 0, 255).astype(np.uint8)
        if len(r3u(img, Q.stroke_width(img))) != r["n_r3u"]: bad.append(r["q"])
    print(f"IC1: {have - len(bad)}/{have} {bad}")
    print("== IC2 R5 が R2 の点検を通る")
    orig = M.arm_R2; M.arm_R2 = lambda img, sw, stats=None: arm_R5(img, sw)
    try: M.ic()
    finally: M.arm_R2 = orig
    import q20_g as G
    G.ARM = lambda i, s, st=None: arm_R5(i, s); G.ic()
    print("== IC3 手描き")
    H, W = 2048, 1448; x0, y0, x1, y1 = 300, 400, 900, 1300
    def U(im):
        cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3); cv2.line(im, (x0, y1), (x0 + 420, y1), 0, 3)
    cases = []
    im = np.full((H, W), 255, np.uint8); U(im); cv2.line(im, (x1 + 100, y0), (x1 + 300, y0), 0, 3); cv2.line(im, (x0 + 520, y1), (x0 + 720, y1), 0, 3)
    cases.append(("(a) 2本とも続く", im, 0))
    im = np.full((H, W), 255, np.uint8); U(im); cv2.line(im, (x1 + 100, y0), (x1 + 300, y0), 0, 3); cases.append(("(b) 1本だけ続く", im, 1))
    im = np.full((H, W), 255, np.uint8); U(im); cases.append(("(c) 先に何も無い", im, 1))
    im = np.full((H, W), 255, np.uint8)
    cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3); cv2.line(im, (x1, y0), (x1, y0 + 60), 0, 3); cv2.line(im, (x0, y1), (x0 + 60, y1), 0, 3)
    cases.append(("(d) 3角の断片", im, 1))
    for name, im, want in cases:
        st = {}; rotate_rects5(im < 128, Q.stroke_width(im), st)
        print(f"{name}: 回す {st['n_rot']} 回さない {st['n_skip']} → {'合' if st['n_rot'] == want else '外れ'}")
    print("== IC4 診断の8個(作る頁)")
    want = {("q12_09", 8): 0, ("q17_08", 4): 0, ("q22_133", 3): 0, ("q20_08", 2): 1, ("q20_08", 7): 1, ("q20_13", 2): 1, ("q20_13", 4): 1, ("q22_128", 3): 1}
    ok = 0
    for (q, c), wn in want.items():
        g = cv2.imread(f"data/frames/q24_hearing/img/{q}_layer.png", 0); st = {}
        rotate_rects5(g < 128, Q.stroke_width(np.where(g < 128, 0, 255).astype(np.uint8)), st)
        got = 0 if c in st["skipped"] else 1; ok += got == wn
        print(f"  {q} 成分{c}: 期待 {'回す' if wn else '回さない'} → {'回す' if got else '回さない'}")
    print(f"IC4: {ok}/8")


def syn_job(r):
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        for k, f in {"R3u": lambda: r3u(img, sw), "R5": lambda: arm_R5(img, sw)}.items():
            p = f(); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        out.append(row)
    return out


def syn():
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, Q.rows("tune")) for x in ch]
    json.dump(rows, open("data/frames/q25_syn_tune.json", "w"))
    print("合成の調整の組 頁", len({r['q'] for r in rows}))
    for k in ("R3u", "R5"):
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:4s} 平均 {np.mean(meds):.4f} d1-3 {np.mean(meds[1:]):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")


def pages_job(t):
    q, lp, pp, v, src = t
    g = cv2.imread(lp, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img); st = {}
    return q, lp, pp, r3u(img, sw), arm_R5(img, sw, st), st


DEV6 = {"q20_08", "q20_13", "q22_128", "q12_09", "q17_08", "q22_133"}


def pages():
    base = R4.r3u_answers(); J = R3.judged()
    EX = {"integrated", "unusable", "__none__", "not_frame"}
    keep = [j for j in J if base[j[0]] not in EX]
    print("作者が判定した頁", len(J), "/ 頁の答えで外す", len(J) - len(keep))
    with Pool(8) as p: res = p.map(pages_job, keep)
    OUT = "data/frames/q25_hearing/"; os.makedirs(OUT + "img", exist_ok=True); items, log = [], []
    for q, lp, pp, pu, p5, st in res:
        ch = not M.same(pu, p5)
        log.append({"q": q, "r3u_answer": base[q], "n_r3u": len(pu), "n_r5": len(p5), "changed": ch, "n_skip": st["n_skip"], "dev6": q in DEV6})
        if not ch: continue
        g = cv2.imread(lp, 0); shutil.copy(pp, OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        cv2.imwrite(OUT + f"img/{q}_r5.png", S.overlay(g, p5))
        items.append({"id": q, "images": [
            {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
            {"id": "pred", "src": f"img/{q}_r5.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
        print(q, "作る頁" if q in DEV6 else "", "R3u の答え", base[q], "コマ", len(pu), "→", len(p5), "回さない", st["n_skip"])
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("変わった頁", len(items), "(作る頁", sum(1 for i in items if i["id"] in DEV6), ") / 回さなかった計", sum(r["n_skip"] for r in log),
          "/ R5 のコマが少ない頁", sum(1 for r in log if r["n_r5"] < r["n_r3u"]))
    random.Random(20261124).shuffle(items)
    spec = json.load(open("data/frames/q22_hearing/questions.json"))
    spec.update(interview_id="q25_panel_guess_r5_20261124", page_title="推し量ったコマ Q25",
                question="色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(前に答えた頁を、直したやり方でもう一度)",
                decides="コの字の破片のうち、腕の先に線が続くものを回さない直しが効いたかが決まる", items=items)
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    print("表:", len(items), "行")


if __name__ == "__main__":
    {"ic": ic, "syn": syn, "pages": pages}[sys.argv[1]]()
