"""Q18(登録 doc/q18_rotate_join_fixes_collinear_max_registration_20261123.md)。R2 = R + 同じ直線上の結び + コマを大きく取る。
使い方: q18_r2.py ic | dev | tune | check | author"""
import sys, os, json
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q16_rotate_join as R, q15_switch as S

D, TH = 0.2, 30
COL_TH = 10  # 同じ直線とみなす向きの許し(度)
OPT = {"envelope": False, "max_merge": True}
MERGE_TAU = 0.5  # 隔てる線のうち証拠(本物の墨・結んだ線)の割合がこれ未満なら1つにまとめる
TRACE = 40  # 同じ直線の判定に使う向きは細線を 40px たどって取る


def clear_between(ink, a, b, skip):
    """両端から自分の線の墨を抜けた後(最大 skip×4 px)、間に墨が無いか"""
    L = np.linalg.norm(b - a); ts = np.arange(0, L, 1.0)
    H, W = ink.shape  # 丸めで画の端(= 大きさ)に出る添字を収める(Q21 追補1。前に落ちずに回った計算の出力は変わらない)
    v = [bool(ink[min(int(round(p[0])), H - 1), min(int(round(p[1])), W - 1)]) for p in (a + (b - a) * t / L for t in ts)]
    i = 0
    while i < len(v) and v[i] and i < 4 * skip: i += 1
    j = len(v) - 1
    while j > i and v[j] and (len(v) - 1 - j) < 4 * skip: j -= 1
    return not any(v[i:j + 1])


def endpoints_long(sk):
    """R.endpoints と同じ端点(ひげを外す)。向きは TRACE px たどった細線の主成分(端点の外向き)"""
    from collections import deque
    h, w = sk.shape; res = []
    nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    junc = sk & (nb >= 3)
    for p, d0 in R.endpoints(sk):
        y, x = int(p[0]), int(p[1]); seen = {(y, x)}; q = deque([(y, x, 0)]); pts = [(y, x)]
        while q:
            cy, cx, dd = q.popleft()
            if dd >= TRACE or (dd > 0 and junc[cy, cx]): continue  # 分かれ目で止める
            for dy, dx in R.K8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and sk[ny, nx] and (ny, nx) not in seen:
                    seen.add((ny, nx)); q.append((ny, nx, dd + 1)); pts.append((ny, nx))
        P = np.array(pts, float); c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c); d = vt[0]
        if d @ d0 < 0: d = -d
        res.append((p, d, d0))
    return res


def join_ends2(ink, sw, stats=None):
    h, w = ink.shape; lim = D * min(h, w); ct = np.cos(np.radians(TH)); cc = np.cos(np.radians(COL_TH))
    EL = endpoints_long(skeletonize(ink)); E = [(p, d0) for p, _, d0 in EL]; out = ink.copy().astype(np.uint8); used = set()
    col, gen = [], []
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            pi, di = E[i]; pj, dj = E[j]; v = pj - pi; L = np.linalg.norm(v)
            if L < 1: continue
            u = v / L; li, lj = EL[i][1], EL[j][1]
            off = max(abs(li[0] * v[1] - li[1] * v[0]), abs(lj[0] * v[1] - lj[1] * v[0]))
            if li @ u >= cc and lj @ (-u) >= cc: col.append((L, i, j))
            elif L <= lim and di @ u >= ct and dj @ (-u) >= ct: gen.append((L, i, j))
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    big = [i + 1 for i, sl in enumerate(ndimage.find_objects(lab))
           if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= 0.03 * min(h, w)]
    solid = np.isin(lab, big)  # 消し残りの粒(外接矩形の長辺が短辺の 3% 未満)は間の墨に数えない
    ncol = 0
    for L, i, j in sorted(col):
        if i in used or j in used: continue
        if not clear_between(solid, E[i][0], E[j][0], sw + 3): continue
        used |= {i, j}; ncol += 1
        cv2.line(out, (int(E[i][0][1]), int(E[i][0][0])), (int(E[j][0][1]), int(E[j][0][0])), 1, sw)
    # 角: 向きが 60〜120° の2つの端点を延ばし、交わる点で結ぶ(距離の上限なし、間に墨が無いとき)
    corner = []
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            if i in used or j in used: continue
            pi, li = E[i][0], EL[i][1]; pj, lj = E[j][0], EL[j][1]
            if abs(li @ lj) > np.cos(np.radians(60)): continue
            A = np.array([li, -lj]).T
            try: ti, tj = np.linalg.solve(A, pj - pi)
            except np.linalg.LinAlgError: continue
            if ti <= 0 or tj <= 0: continue
            X = pi + li * ti
            if not (0 <= X[0] < h and 0 <= X[1] < w): continue
            corner.append((max(ti, tj), i, j, X))
    nco = 0
    for L, i, j, X in sorted(corner, key=lambda c: c[0]):
        if i in used or j in used: continue
        if not (clear_between(solid, E[i][0], X, sw + 3) and clear_between(solid, E[j][0], X, sw + 3)): continue
        used |= {i, j}; nco += 1
        for k in (i, j): cv2.line(out, (int(E[k][0][1]), int(E[k][0][0])), (int(round(X[1])), int(round(X[0]))), 1, sw)
    nj = 0
    for L, i, j in sorted(gen):
        if i in used or j in used: continue
        used |= {i, j}; nj += 1
        cv2.line(out, (int(E[i][0][1]), int(E[i][0][0])), (int(E[j][0][1]), int(E[j][0][0])), 1, sw)
    ne = 0
    for k, (p, d) in enumerate(E):
        if k in used: continue
        q = p.copy(); hit = False; t = 0; left_own = False; cur = out > 0
        while t < lim:
            q = q + d; t += 1
            y, x = int(round(q[0])), int(round(q[1]))
            if not (0 <= y < h and 0 <= x < w): hit = True; break
            if cur[y, x]:
                if left_own: hit = True; break
                continue  # まだ自分の線の中
            left_own = True
        if hit:
            ne += 1
            cv2.line(out, (int(p[1]), int(p[0])), (int(np.clip(q[1], 0, w - 1)), int(np.clip(q[0], 0, h - 1))), 1, sw)
    if stats is not None: stats.update(n_end=len(E), n_col=ncol, n_corner=nco, n_join=nj, n_ext=ne)
    return out > 0


def envelope(ink, sw):
    ys, xs = np.nonzero(ink); out = np.zeros(ink.shape, np.uint8)
    if len(ys): cv2.rectangle(out, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), 1, sw)
    return out > 0


def merge_weak(keep, line, evid):
    """隣り合う区画を隔てる線の画素(両方に 2px 以内)のうち、証拠の割合 < MERGE_TAU なら1つにまとめる(コマを大きく取る)"""
    if len(keep) < 2: return keep
    h, w = line.shape; lab = np.zeros((h, w), np.int32)
    for k, m in enumerate(keep, 1): lab[m] = k
    ys, xs = np.nonzero(line); pad = np.pad(lab, 2)
    near = np.stack([pad[ys + dy + 2, xs + dx + 2] for dy in range(-2, 3) for dx in range(-2, 3)], 1)
    S = np.sort(near, 1); cnt = ((np.diff(S, axis=1) != 0) & (S[:, 1:] > 0)).sum(1) + (S[:, 0] > 0)
    sel = cnt == 2
    A = np.where(S[sel] > 0, S[sel], 10 ** 6).min(1); B = S[sel].max(1); ev = evid[ys[sel], xs[sel]]
    parent = list(range(len(keep) + 1))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    pairs = {}
    for a, b, e in zip(A, B, ev): t = pairs.setdefault((int(a), int(b)), [0, 0]); t[0] += 1; t[1] += int(e)
    nm = 0
    for (a, b), (nt, ne) in pairs.items():
        if nt >= 10 and ne / nt < MERGE_TAU and find(a) != find(b): parent[find(a)] = find(b); nm += 1
    groups = {}
    for k in range(1, len(keep) + 1): groups.setdefault(find(k), []).append(k)
    out = []
    for g in groups.values():
        m = np.zeros((h, w), bool)
        for k in g: m |= keep[k - 1]
        if len(g) > 1: m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0  # 間の線を埋める
        out.append(m)
    return out


def regions(line, sw, evid=None):
    h, w = line.shape
    line = line.copy(); line[0, :] = line[-1, :] = line[:, 0] = line[:, -1] = True
    lab, n = ndimage.label(~line)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    regs = []
    for i in range(1, n + 1):
        if sizes[i - 1] < Q.MIN_AREA * h * w: continue
        m = lab == i
        if m[1].any() and m[-2].any() and m[:, 1].any() and m[:, -2].any(): continue
        regs.append(m)
    keep = []
    for m in regs:
        f = ndimage.binary_fill_holes(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if any((f & o).sum() > 0.5 * o.sum() for o in regs if o is not m): continue  # 別の区画の半分以上を囲むもの(余白とノドの網)
        keep.append(m)
    if OPT["max_merge"] and evid is not None: keep = merge_weak(keep, line, evid)
    return Q.grow(keep, sw)


RECT_IN2 = 0.97  # R2 の長方形の判定: 墨の 97% 以上が外周の上(内側に区切り線を持つ成分は回さない)


def arm_R2(img, sw, stats=None):
    ink = img < 128
    old = R.RECT_IN; R.RECT_IN = RECT_IN2
    try: a = R.rotate_rects(ink, sw, stats)
    finally: R.RECT_IN = old
    if OPT["envelope"]: a = a | envelope(ink, sw)
    line = join_ends2(a, sw, stats)
    rot_only = a & ~ink
    return regions(line, sw, evid=line & ~rot_only)


DEV = [("q16", q) for q in ("q12_01", "q12_02", "q12_03", "q12_04", "q12_06", "q12_07", "q12_08", "q12_09", "q12_10")] + \
      [("q17", f"q17_{i:02d}") for i in range(1, 21)]


def load_dev(d, q):
    g = cv2.imread(f"data/frames/{d}_hearing/img/{q}_layer.png", 0)
    return g, np.where(g < 128, 0, 255).astype(np.uint8)


def same(a, b):
    return len(a) == len(b) and all(any((x == y).all() for y in b) for x in a)


def dev_job(dq):
    d, q = dq; g, img = load_dev(d, q); sw = Q.stroke_width(img)
    r = R.arm_R(img, sw, R_D, R_T); st = {}; r2 = arm_R2(img, sw, st)
    return d, q, g, r, r2, st


R_D, R_T = 0.2, 30


def dev(tag):
    out = f"data/frames/q18_dev/{tag}/"; os.makedirs(out, exist_ok=True); ch = []
    with Pool(8) as p:
        res = p.map(dev_job, DEV)
    for d, q, g, r, r2, st in res:
        s = same(r, r2)
        print(q, "R", len(r), "R2", len(r2), "同じ" if s else "変わった", st)
        if not s:
            cv2.imwrite(out + f"{q}_r2.png", S.overlay(g, r2)); ch.append((d, q))
    if ch:
        ims = [np.vstack([cv2.resize(cv2.imread(f"data/frames/{d}_hearing/img/{q}_r.png"), (290, 410)),
                          cv2.resize(cv2.imread(out + f"{q}_r2.png"), (290, 410))]) for d, q in ch]
        rows = [np.hstack(ims[i:i + 7] + [np.full_like(ims[0], 255)] * (7 - len(ims[i:i + 7]))) for i in range(0, len(ims), 7)]
        cv2.imwrite(out + "sheet.png", np.vstack(rows))
    print("変わった頁", len(ch), [q for _, q in ch])


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "dev": dev(sys.argv[2])


def ic():
    for name, kw, need in (("IC1-1 切らない", {}, 0.99), ("IC1-2 右辺の真ん中 30% を消す", {"gap": True}, 0.99), ("IC1-3 斜めの下辺を4破片", {"slant": True}, 0.95)):
        img, polys = R.rect_img(**kw); truth = Q.truth_masks(polys, img.shape); sw = Q.stroke_width(img)
        pred = arm_R2(img, sw); v, _ = Q.page_value(truth, pred)
        print(f"{name}: 推し量り {len(pred)} / 値 {v:.4f} → {'合' if len(pred) == 5 and v >= need else '外れ'}")
    # IC2-1: 上下2コマが1本の区切り線を共有し、区切り線の真ん中 600px を消す → 2コマ
    h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
    cv2.rectangle(img, (60, 60), (1388, 1988), 0, 3); cv2.line(img, (60, 1000), (1388, 1000), 0, 3)
    cv2.line(img, (424, 1000), (1024, 1000), 255, 9)
    polys = [np.array([[60, 60], [1388, 60], [1388, 1000], [60, 1000]], float), np.array([[60, 1000], [1388, 1000], [1388, 1988], [60, 1988]], float)]
    pred = arm_R2(img, Q.stroke_width(img)); v, _ = Q.page_value(Q.truth_masks(polys, img.shape), pred)
    print(f"IC2-1 区切り線の真ん中 600px を消す: 推し量り {len(pred)} / 値 {v:.4f} → {'合' if len(pred) == 2 and v >= 0.99 else '外れ'}")
    # IC2-2: 斜めの下辺(左 1000 → 右 900)の真ん中 300px を消した台形1コマ
    img = np.full((h, w), 255, np.uint8)
    P = np.array([[60, 60], [1388, 60], [1388, 900], [60, 1000]], float)
    cv2.polylines(img, [P.astype(np.int32)], True, 0, 3)
    a, b = P[2], P[3]; m = (a + b) / 2; u = (b - a) / np.linalg.norm(b - a)
    cv2.line(img, tuple(np.round(m - u * 150).astype(int)), tuple(np.round(m + u * 150).astype(int)), 255, 9)
    pred = arm_R2(img, Q.stroke_width(img)); v, _ = Q.page_value(Q.truth_masks([P], img.shape), pred)
    print(f"IC2-2 斜めの辺の 300px を消す: 推し量り {len(pred)} / 値 {v:.4f} → {'合' if len(pred) == 1 and v >= 0.99 else '外れ'}")


def syn_job(r):
    fr, _, polys = Q.load_page(r)
    truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        p1 = R.arm_R(img, sw, R_D, R_T); p2 = arm_R2(img, sw)
        out.append({"q": r["q"], "cut": ck, "n_true": len(truth), "R": Q.page_value(truth, p1)[0], "R2": Q.page_value(truth, p2)[0],
                    "nR": len(p1), "nR2": len(p2)})
    return out


def syn(split):
    with Pool(8) as p:
        rows = [x for ch in p.imap_unordered(syn_job, Q.rows(split)) for x in ch]
    json.dump(rows, open(f"data/frames/q18_{split}_rows.json", "w"))
    for c in T.CUTS:
        rr = [r for r in rows if r["cut"] == c]
        print(f"{split} {c}: R {np.median([r['R'] for r in rr]):.3f} / R2 {np.median([r['R2'] for r in rr]):.3f}"
              f" | 多い頁 R {sum(r['nR'] > r['n_true'] for r in rr)} R2 {sum(r['nR2'] > r['n_true'] for r in rr)}"
              f" | 少ない頁 R {sum(r['nR'] < r['n_true'] for r in rr)} R2 {sum(r['nR2'] < r['n_true'] for r in rr)}  (頁 {len(rr)})")


if __name__ == "__main__" and sys.argv[1] in ("ic", "tune", "check"):
    if sys.argv[1] == "ic": ic()
    else: syn(sys.argv[1])


def build_hearing():
    """変わった頁だけ聞き直す表。見せる画は Q17 と同じ3枚(Q16 の頁は頁の絵が Q12 の画)"""
    import random, shutil
    OUT = "data/frames/q18_hearing/"; os.makedirs(OUT + "img", exist_ok=True); items = []; log = []
    for d, q in DEV:
        g, img = load_dev(d, q); sw = Q.stroke_width(img)
        r = R.arm_R(img, sw, R_D, R_T); r2 = arm_R2(img, sw)
        if same(r, r2): log.append({"q": q, "changed": False, "nR": len(r)}); continue
        page = f"data/census/q12_trial20_images_20261122/{q}_page.png" if d == "q16" else f"data/frames/q17_hearing/img/{q}_page.png"
        shutil.copy(page, OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        cv2.imwrite(OUT + f"img/{q}_r2.png", S.overlay(g, r2))
        log.append({"q": q, "changed": True, "nR": len(r), "nR2": len(r2)})
        items.append({"id": f"{q}_r2", "images": [
            {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層"},
            {"id": "pred", "src": f"img/{q}_r2.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
    random.Random(20261123).shuffle(items)
    spec = {"interview_id": "q18_panel_guess_r2_20261123", "page_title": "推し量ったコマ Q18",
            "question": "色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(前に答えた頁を、直したやり方でもう一度)",
            "unit": "推し量ったコマの組(頁に1組)",
            "decides": "つなぎすぎ・大きく取る・斜めの直しが効いたかが決まる",
            "choices": [{"value": "match", "label": "合っている", "help": "コマの数も形も合う"},
                        {"value": "near", "label": "ほぼ合う", "help": "1〜2コマ違う(足りない・余計・つながっている)"},
                        {"value": "wrong", "label": "違う", "help": "3コマ以上違う、または形が大きく違う"},
                        {"value": "not_frame", "label": "この層は枠ではない", "help": "真ん中の層がコマ枠の層ではない"}],
            "items": items}
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("行", len(items))


if __name__ == "__main__" and sys.argv[1] == "author": build_hearing()
