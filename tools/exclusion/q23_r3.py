"""Q23(登録 doc/q23_rotate_only_three_corner_fragments_registration_20261124.md)。
R3 = R2 の回転の対象を「角が3つ以上の破片」に限ったもの(ユーザーの定義)。
  ic    : IC1〜IC4
  syn   : 合成の調整の組 R2 / R3(CORNER_LEN 2%)/ 報告 1%・3%
  check : 合成の点検の組(C1 を読んだ後、報告だけ)
  pages : 作者が R2 を判定した頁で R3 が変わる頁 → 聞き直しの表
"""
import sys, os, json, glob, csv, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q15_switch as S, q16_rotate_join as R, q18_r2 as M

CORNER_LEN = 0.02   # 頁の短辺に対する、角の切れ端を見る長さ
CORNER_COV = 0.80   # その区間を墨(帯)が覆う割合
MIN_CORNERS = 3


def corner_flags(box, compd, short, clen=None):
    L = (CORNER_LEN if clen is None else clen) * short; fl = []; h, w = compd.shape
    for a in range(4):
        v = box[a]; ok = True
        for b in ((a + 1) % 4, (a + 3) % 4):
            d = box[b] - v; dl = np.linalg.norm(d)
            if dl < 1: ok = False; break
            u = d / dl; ts = np.arange(0, min(L, dl) + 1e-6, 1.0)
            P = np.round(v[None] + ts[:, None] * u[None]).astype(int)
            P[:, 0] = np.clip(P[:, 0], 0, w - 1); P[:, 1] = np.clip(P[:, 1], 0, h - 1)
            if compd[P[:, 1], P[:, 0]].mean() < CORNER_COV: ok = False; break
        fl.append(ok)
    return fl


def corners(box, compd, short, clen=None):
    return sum(corner_flags(box, compd, short, clen))


def adjacent_pair(fl):
    """1辺の両端に角がある(追補2 R3u: コの字・3角の断片)"""
    return any(fl[a] and fl[(a + 1) % 4] for a in range(4))


def rotate_rects3(ink, sw, stats=None, clen=None, mode="three"):
    """R.rotate_rects(RECT_IN = R2 の 0.97)と同じ。加えて角が MIN_CORNERS 以上の成分だけ回す"""
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy(); k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8); n2 = n3 = 0; ncorn = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < 0.05 * short: continue
        ys, xs = np.nonzero(lab[sl] == i); ys = ys + sl[0].start; xs = xs + sl[1].start
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)); box = cv2.boxPoints(rect)
        per = np.zeros((h, w), np.uint8); cv2.polylines(per, [np.round(box).astype(np.int32)], True, 1, 1)
        if (cv2.dilate(per, k) > 0)[ys, xs].mean() < M.RECT_IN2: continue
        comp = np.zeros((h, w), np.uint8); comp[ys, xs] = 1; cd = cv2.dilate(comp, k) > 0
        pys, pxs = np.nonzero(per)
        if cd[pys, pxs].mean() < R.RECT_COVER: continue
        n2 += 1; fl = corner_flags(box, cd, short, clen); c = sum(fl); ncorn.append(c)
        if (c < MIN_CORNERS) if mode == "three" else (not adjacent_pair(fl)): continue
        n3 += 1; cx, cy = rect[0]
        x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
        okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h); out[y2[okm], x2[okm]] = True
    if stats is not None: stats.update(n_rot_r2=n2, n_rot_r3=n3, corners=ncorn)
    return out


def arm_R3(img, sw, stats=None, clen=None, mode="three"):
    ink = img < 128
    a = rotate_rects3(ink, sw, stats, clen, mode)
    line = M.join_ends2(a, sw)
    return M.regions(line, sw, evid=line & ~(a & ~ink))


def shapes():
    """IC3 の手描きの形: 戻りは [(名前, 画, 期待する角の数)]"""
    H, W = 2048, 1448; out = []
    def blank(): return np.full((H, W), 255, np.uint8)
    x0, y0, x1, y1 = 300, 400, 1100, 1300
    im = blank(); cv2.rectangle(im, (x0, y0), (x1, y1), 0, 3); out.append(("閉じた長方形", im, 4))
    im = blank(); cv2.rectangle(im, (x0, y0), (x1, y1), 0, 3); cv2.line(im, (x1, 700), (x1, 1000), 255, 9); out.append(("1辺の真ん中を切った長方形", im, 4))
    for name, stub, want in (("3角の断片(切れ端 60px)", 60, 3), ("切れ端 10px の断片", 10, 1)):
        im = blank()
        cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3)   # 3頂点を結ぶ2辺(上・左)
        cv2.line(im, (x1, y0), (x1, y0 + stub), 0, 3); cv2.line(im, (x0, y1), (x0 + stub, y1), 0, 3)  # 外側の角の切れ端
        out.append((name, im, want))
    im = blank(); cv2.line(im, (x0, y0), (x1, y0), 0, 3); cv2.line(im, (x0, y0), (x0, y1), 0, 3); out.append(("L 字", im, 1))
    return out


def ic():
    print("== IC1 R2 = Q18"); M.ic()
    want = {r["q"]: r.get("nR2", r["nR"]) for r in json.load(open("data/frames/q18_hearing/arm_log.json"))}
    bad = []
    for d, q in M.DEV:
        g, img = M.load_dev(d, q)
        if len(M.arm_R2(img, Q.stroke_width(img))) != want[q]: bad.append(q)
    print(f"IC1 29頁: {29 - len(bad)}/29 {bad}")
    print("== IC2 R3 が R2 の点検を通る")
    orig = M.arm_R2; M.arm_R2 = lambda img, sw, stats=None: arm_R3(img, sw)
    try: M.ic()
    finally: M.arm_R2 = orig
    import q20_g as G
    G.ARM = lambda i, s, st=None: arm_R3(i, s); G.ic()
    print("== IC3 角の数")
    for name, im, wn in shapes():
        ink = im < 128; sw = Q.stroke_width(im); st = {}; rotate_rects3(ink, sw, st)
        # 角の数は回転の前の決まり(外周の覆い)に関わらず、成分そのものに数える(追補1: L 字は前の決まりで落ちて数えられていなかった)
        ys, xs = np.nonzero(ink); box = cv2.boxPoints(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)))
        k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8); cd = cv2.dilate(ink.astype(np.uint8), k) > 0
        got = corners(box, cd, min(ink.shape)); print(f"{name}: 角 {got} 期待 {wn} 回す {st['n_rot_r3']} → {'合' if got == wn else '外れ'}")
    print("== IC4 診断の頁(作る頁)")
    import q23_oversplit_diag as Dg
    for q, path, pairs, _ in Dg.CASES:
        g = cv2.imread(path, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img); st = {}
        p2 = M.arm_R2(img, sw); p3 = arm_R3(img, sw, st)
        print(q, "R2", len(p2), "→ R3", len(p3), "回す成分 R2", st["n_rot_r2"], "R3", st["n_rot_r3"], "角", st["corners"])
        cv2.imwrite(Dg.OUT + f"{q}_r3.png", S.overlay(g, p3))


def syn_job(args):
    r, split = args
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        arms = {"R2": lambda: M.arm_R2(img, sw), "R3": lambda: arm_R3(img, sw), "R3u": lambda: arm_R3(img, sw, mode="adj")}
        if split == "tune": arms.update({"R3_1%": lambda: arm_R3(img, sw, clen=0.01), "R3_3%": lambda: arm_R3(img, sw, clen=0.03)})
        if SEL: arms = {k: v for k, v in arms.items() if k in SEL}
        for k, f in arms.items():
            p = f(); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        out.append(row)
    return out


SEL = []


def syn(split):
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, [(r, split) for r in Q.rows(split)]) for x in ch]
    json.dump(rows, open(f"data/frames/q23_syn_{split}{'_' + '_'.join(SEL) if SEL else ''}.json", "w"))
    print(f"合成の{split}の組 頁", len({r['q'] for r in rows}))
    for k in [k for k in rows[0] if k.startswith("R")]:
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:6s} 平均 {np.mean(meds):.4f} d1-3 {np.mean(meds[1:]):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")


def latest(path):
    a = {}
    for l in open(path):
        r = json.loads(l); a[r["item_id"].rsplit("_", 1)[0] if r["item_id"].count("_") > 1 else r["item_id"]] = r
    return a


def judged():
    """作者が R2 を判定した頁: [(q, 層の画, 頁の画, R2 の答え(値), どの聞き取り)]"""
    out = []
    a16 = latest("data/frames/q16_hearing/q16_panel_guess_20261123_answers.jsonl")
    a17 = latest("data/frames/q17_hearing/q17_panel_guess_new_pages_20261123_answers.jsonl")
    a18 = latest("data/frames/q18_hearing/q18_panel_guess_r2_20261123_answers.jsonl")
    for d, q in M.DEV:  # Q18: R2 が R と変わった頁は Q18 の答え、変わらない頁は Q16・Q17 の答えを引き継ぐ(Q18 追補2)
        r = a18.get(q) or (a16 if d == "q16" else a17)[q]
        page = f"data/census/q12_trial20_images_20261122/{q}_page.png" if d == "q16" else f"data/frames/q17_hearing/img/{q}_page.png"
        out.append((q, f"data/frames/{d}_hearing/img/{q}_layer.png", page, r["value"], "q18" if q in a18 else d))
    log21 = {r["id"]: r for r in json.load(open("data/frames/q21_hearing/arm_log.json"))}
    for s in ("s1", "s2"):
        for l in open(f"data/frames/q21_hearing/q21_panel_guess_r2f_20261123_{s}_answers.jsonl"):
            r = json.loads(l)
            if "R2" in log21[r["item_id"]]["arms"]:
                q = log21[r["item_id"]]["q"]; out = [o for o in out if o[0] != q]
                out.append((q, f"data/frames/q21_hearing/img/{q}_layer.png", f"data/frames/q21_hearing/img/{q}_page.png", r["value"], "q21"))
    for q, r in latest("data/frames/q22_hearing/q22_panel_guess_r2_broaden_20261124_answers.jsonl").items():
        out.append((q, f"data/frames/q22_hearing/img/{q}_layer.png", f"data/frames/q22_hearing/img/{q}_page.png", r["value"], "q22"))
    return out


EXCL = {"integrated", "unusable", "__none__", "not_frame"}  # 頁の答え(腕に依らない)。追補2: 聞き直さない


def pages_job(t):
    q, lp, pp, v, src = t
    g = cv2.imread(lp, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img)
    p2 = M.arm_R2(img, sw); p3 = arm_R3(img, sw); pu = arm_R3(img, sw, mode="adj")
    return q, lp, pp, v, src, p2, p3, pu


def pages():
    J = judged(); print("作者が R2 を判定した頁", len(J), {s: sum(1 for j in J if j[4] == s) for s in ("q16", "q17", "q18", "q21", "q22")})
    with Pool(8) as p: res = p.map(pages_job, J)
    OUT = "data/frames/q23_hearing/"; os.makedirs(OUT + "img", exist_ok=True); items, log = [], []
    rng = random.Random(20261124); nskip = 0
    for q, lp, pp, v, src, p2, p3, pu in res:
        c3, cu = not M.same(p2, p3), not M.same(p2, pu)
        log.append({"q": q, "src": src, "r2_answer": v, "n_r2": len(p2), "n_r3": len(p3), "n_r3u": len(pu), "changed_r3": c3, "changed_r3u": cu})
        if not (c3 or cu): continue
        if v in EXCL: nskip += 1; print(q, "前の答え", v, "→ 聞き直さない"); continue
        g = cv2.imread(lp, 0); shutil.copy(pp, OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        rows = []
        if c3 and cu and M.same(p3, pu): rows.append((["R3", "R3u"], p3))
        else:
            if c3: rows.append((["R3"], p3))
            if cu: rows.append((["R3u"], pu))
        tags = ["x"] if len(rows) == 1 else rng.sample(["a", "b"], 2)
        for (arms, pr), t in zip(rows, tags):
            cv2.imwrite(OUT + f"img/{q}_{t}.png", S.overlay(g, pr))
            items.append({"id": f"{q}_{t}", "images": [
                {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
                {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
                {"id": "pred", "src": f"img/{q}_{t}.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
            log[-1].setdefault("rows", []).append({"id": f"{q}_{t}", "arms": arms, "n": len(pr)})
        print(q, src, "R2 の答え", v, "コマ R2", len(p2), "R3", len(p3) if c3 else "=", "R3u", len(pu) if cu else "=")
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("変わった頁(聞き直す)", len({i['id'].rsplit('_', 1)[0] for i in items}), "/ 聞き直さない", nskip, "/ 行", len(items),
          "/ R3 で変わる", sum(r["changed_r3"] for r in log), "/ R3u で変わる", sum(r["changed_r3u"] for r in log))
    for f in glob.glob(OUT + "questions*.json"): os.remove(f)
    rng.shuffle(items)
    ses = [items] if len(items) <= 20 else [items[0::2], items[1::2]]
    for i, its in enumerate(ses, 1):
        sfx = "" if len(ses) == 1 else f"_s{i}"
        spec = json.load(open("data/frames/q22_hearing/questions.json"))
        spec.update(interview_id=f"q23_panel_guess_r3_20261124{sfx}", page_title=f"推し量ったコマ Q23{sfx}",
                    question="色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(前に答えた頁を、直したやり方でもう一度。同じ頁が2回出ることがあります。それぞれ別のやり方です)",
                    decides="枠の破片を回して補うとき、どの形の破片を回すかの直しが効いたかが決まる", items=its)
        json.dump(spec, open(OUT + f"questions{sfx}.json", "w"), ensure_ascii=False, indent=1)
        print(f"表{sfx}: {len(its)} 行")


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "ic": ic()
    elif m == "syn": SEL[:] = sys.argv[2:]; syn("tune")
    elif m == "check": SEL[:] = sys.argv[2:]; syn("check")
    elif m == "pages": pages()
