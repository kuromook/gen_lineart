"""Q26(登録 doc/q26_t_divider_extend_registration_20261124.md)。
R6 = R5 の結びの後に、T 字の付け根を持つまっすぐな区切り線の途切れた端を、上限なしに延ばして直角の線まで通す。
  ic / syn / pages
"""
import sys, os, json, glob, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q15_switch as S, q16_rotate_join as R, q18_r2 as M, q23_r3 as R3, q24_r4 as R4, q25_r5 as R5

ANCHOR_MIN = 0.10   # 付け根までの長さの下限(短辺に対する割合)
PERP_HALF, PERP_COV = 20, 0.80
K8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def walk(sk, junc, p, maxlen):
    h, w = sk.shape; path = [p]; seen = {p}; cur = p
    while len(path) < maxlen:
        nx = [(cur[0] + dy, cur[1] + dx) for dy, dx in K8 if 0 <= cur[0] + dy < h and 0 <= cur[1] + dx < w and sk[cur[0] + dy, cur[1] + dx] and (cur[0] + dy, cur[1] + dx) not in seen]
        if not nx: return path, False
        jn = [q for q in nx if junc[q]]
        if jn: path.append(jn[0]); return path, True
        cur = nx[0]; seen.add(cur); path.append(cur)
    return path, False


def perpendicular(line, hit, d):
    h, w = line.shape; best = 0.0
    for ang in range(60, 121, 10):
        r = np.radians(ang); n = np.array([d[0] * np.cos(r) - d[1] * np.sin(r), d[0] * np.sin(r) + d[1] * np.cos(r)])
        v = []
        for s in range(-PERP_HALF, PERP_HALF + 1):
            y, x = int(round(hit[0] + n[0] * s)), int(round(hit[1] + n[1] * s))
            v.append(bool(line[y, x]) if 0 <= y < h and 0 <= x < w else False)
        best = max(best, float(np.mean(v)))
    return best >= PERP_COV


def t_extend(line, sw, stats=None):
    h, w = line.shape; short = min(h, w)
    sk = skeletonize(line)
    nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    junc = sk & (nb >= 3)
    out = line.astype(np.uint8).copy(); n_cand = n_ext = 0
    for p, _ in R.endpoints(sk):
        p = (int(p[0]), int(p[1]))
        path, anchored = walk(sk, junc, p, int(0.6 * short))
        if not anchored or len(path) < ANCHOR_MIN * short: continue
        P = np.array(path, float); c = P.mean(0); _, _, vt = np.linalg.svd(P - c); d = vt[0]
        dev = np.abs((P - c) @ np.array([-d[1], d[0]])).max()
        if dev > sw + 3: continue
        if d @ (np.array(p, float) - P[-1]) < 0: d = -d
        n_cand += 1
        q = np.array(p, float); left = False; hit = None
        for _ in range(h + w):
            q = q + d; y, x = int(round(q[0])), int(round(q[1]))
            if not (0 <= y < h and 0 <= x < w): break
            if line[y, x]:
                if left: hit = (y, x); break
                continue
            left = True
        if hit is None or not perpendicular(line, hit, d): continue
        n_ext += 1; cv2.line(out, (p[1], p[0]), (hit[1], hit[0]), 1, sw)
    if stats is not None: stats.update(n_t_cand=n_cand, n_t_ext=n_ext)
    return out > 0


def arm_R6(img, sw, stats=None):
    ink = img < 128; st = {} if stats is None else stats
    a = R5.rotate_rects5(ink, sw, st)
    line = M.join_ends2(a, sw)
    line = t_extend(line, sw, st)
    return M.regions(line, sw, evid=line & ~(a & ~ink))


def ic():
    print("== IC1 R5 = Q25")
    log = json.load(open("data/frames/q25_hearing/arm_log.json")); bad = []
    for r in log:
        if not r["changed"]: continue
        g = cv2.imread(f"data/frames/q25_hearing/img/{r['q']}_layer.png", 0); img = np.where(g < 128, 0, 255).astype(np.uint8)
        if len(R5.arm_R5(img, Q.stroke_width(img))) != r["n_r5"]: bad.append(r["q"])
    print(f"IC1: {sum(r['changed'] for r in log) - len(bad)}/{sum(r['changed'] for r in log)} {bad}")
    print("== IC2 R6 が R2 の点検を通る")
    orig = M.arm_R2; M.arm_R2 = lambda img, sw, stats=None: arm_R6(img, sw)
    try: M.ic()
    finally: M.arm_R2 = orig
    import q20_g as G
    G.ARM = lambda i, s, st=None: arm_R6(i, s); G.ic()
    print("== IC3 手描き")
    H, W = 2048, 1448
    def base():
        im = np.full((H, W), 255, np.uint8); cv2.rectangle(im, (60, 60), (1388, 1988), 0, 3); return im
    cases = []
    im = base(); cv2.line(im, (60, 1200), (1388, 1200), 0, 3); cv2.line(im, (700, 60), (700, 750), 0, 3); cases.append(("(a) 上から下りる縦線が途切れ、先に横の区切り線", im, 3, 1))
    im = np.full((H, W), 255, np.uint8); cv2.line(im, (60, 60), (1388, 60), 0, 3); cv2.line(im, (700, 60), (700, 750), 0, 3)
    cases.append(("(b) 先に何も無い(頁の端へ抜ける)", im, None, 0))
    im = base(); cv2.line(im, (60, 1200), (1388, 1200), 0, 3); cv2.line(im, (700, 450), (700, 800), 0, 3); cases.append(("(c) 付け根の無い縦線(両端とも他の線から 290px より遠い)", im, 2, 0))
    im = base(); cv2.line(im, (60, 1200), (1388, 1200), 0, 3); cv2.line(im, (700, 60), (700, 130), 0, 3); cases.append(("(d) 短い縦線(5%)", im, 2, 0))
    for name, im, wn, we in cases:
        st = {}; pr = arm_R6(im, Q.stroke_width(im), st)
        if wn is None:  # (b) 区画は出ない形。延ばさないことだけを見る
            print(f"{name}: コマ {len(pr)} 延ばした {st['n_t_ext']} → {'合' if st['n_t_ext'] == we else '外れ'}"); continue
        print(f"{name}: コマ {len(pr)} 延ばした {st['n_t_ext']} → {'合' if len(pr) == wn and st['n_t_ext'] == we else '外れ'}")
    print("== IC4 作る頁")
    for q, p in [("q20_02", "data/frames/q21_hearing/img/q20_02_layer.png"), ("q12_06", "data/frames/q16_hearing/img/q12_06_layer.png"), ("q22_034", "data/frames/q22_hearing/img/q22_034_layer.png")]:
        g = cv2.imread(p, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img); st = {}
        p5 = R5.arm_R5(img, sw); p6 = arm_R6(img, sw, st)
        cv2.imwrite(f"data/frames/q26_diag/{q}_r6.png", S.overlay(g, p6))
        print(q, "R5", len(p5), "→ R6", len(p6), st)


def syn_job(r):
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        st = {}
        for k, f in {"R5": lambda: R5.arm_R5(img, sw), "R6": lambda: arm_R6(img, sw, st)}.items():
            p = f(); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        row["n_t_ext"] = st.get("n_t_ext", 0); out.append(row)
    return out


def syn():
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, Q.rows("tune")) for x in ch]
    json.dump(rows, open("data/frames/q26_syn_tune.json", "w"))
    print("合成の調整の組 頁", len({r['q'] for r in rows}), "/ 延ばした計", sum(r["n_t_ext"] for r in rows), "/ 延ばした行", sum(r["n_t_ext"] > 0 for r in rows))
    for k in ("R5", "R6"):
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:3s} 平均 {np.mean(meds):.4f} d1-3 {np.mean(meds[1:]):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")


def r5_answers():
    base = R4.r3u_answers()
    for l in open("data/frames/q25_hearing/q25_panel_guess_r5_20261124_answers.jsonl"):
        a = json.loads(l); base[a["item_id"]] = a["value"]
    return base


DEV3 = {"q20_02", "q12_06", "q22_034"}


def pages_job(t):
    q, lp, pp, v, src = t
    g = cv2.imread(lp, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img); st = {}
    return q, lp, pp, R5.arm_R5(img, sw), arm_R6(img, sw, st), st


def pages():
    base = r5_answers(); J = R3.judged(); EX = {"integrated", "unusable", "__none__", "not_frame"}
    keep = [j for j in J if base[j[0]] not in EX]
    print("作者が判定した頁", len(J), "/ 頁の答えで外す", len(J) - len(keep))
    with Pool(8) as p: res = p.map(pages_job, keep)
    OUT = "data/frames/q26_hearing/"; os.makedirs(OUT + "img", exist_ok=True); items, log = [], []
    for q, lp, pp, p5, p6, st in res:
        ch = not M.same(p5, p6)
        log.append({"q": q, "r5_answer": base[q], "n_r5": len(p5), "n_r6": len(p6), "changed": ch, "n_t_ext": st["n_t_ext"], "dev3": q in DEV3})
        if not ch: continue
        g = cv2.imread(lp, 0); shutil.copy(pp, OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        cv2.imwrite(OUT + f"img/{q}_r6.png", S.overlay(g, p6))
        items.append({"id": q, "images": [
            {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
            {"id": "pred", "src": f"img/{q}_r6.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
        print(q, "作る頁" if q in DEV3 else "", "R5 の答え", base[q], "コマ", len(p5), "→", len(p6), "延ばした", st["n_t_ext"])
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("変わった頁", len(items), "/ 延ばした計", sum(r["n_t_ext"] for r in log))
    random.Random(20261124).shuffle(items)
    spec = json.load(open("data/frames/q22_hearing/questions.json"))
    spec.update(interview_id="q26_panel_guess_r6_20261124", page_title="推し量ったコマ Q26",
                question="色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(前に答えた頁を、直したやり方でもう一度)",
                decides="途中で途切れた区切り線を向かいの線まで延ばす直しが効いたかが決まる", items=items)
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    print("表:", len(items), "行")


if __name__ == "__main__":
    {"ic": ic, "syn": syn, "pages": pages}[sys.argv[1]]()
