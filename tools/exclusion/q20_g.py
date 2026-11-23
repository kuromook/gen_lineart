"""Q20(登録 doc/q20_panel_layout_cut_arm_g_registration_20261124.md)。当て方 G: 全体の長方形 → 端から端まで通る区切り(ノド)で再帰的に割る。
割り切れない所は R2 に任せる。使い方: q20_g.py ic | dev TAG | tune | check RHO | author"""
import sys, os, json
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q16_rotate_join as R, q15_switch as S, q18_r2 as M

DS = 4                      # 探すときの縮尺(1/4、墨は 4×4 の最大で残す)
ANG = np.arange(-20, 20.5, 1.0)
RHO = 0.4                   # 区切りの証拠: 区切りの縁の線が覆う割合(調整する)
INT_MAX = 0.10              # ノドの中の墨の割合の上限
W_MAX_FULL = 48             # ノドの幅の上限(px、長辺 2048)
MIN_SIDE = 0.05             # 割った両側の最小の幅(短辺の割合)
MAX_DEPTH = 8


def downsample(ink):
    h, w = ink.shape; H, W = h // DS, w // DS
    return ink[:H * DS, :W * DS].reshape(H, DS, W, DS).max((1, 3))


def best_cut(reg_s, ink_s, horizontal, min_side):
    """reg_s: 領域(縮小)、ink_s: 墨(縮小)。横(または縦)の区切りで一番証拠の強いもの: (score, φ, s1, s2) か None"""
    ys, xs = np.nonzero(reg_s); iy, ix = np.nonzero(ink_s & reg_s)
    if len(ys) == 0: return None
    best = None
    for a in ANG:
        phi = np.radians(a)
        if horizontal: n = (-np.sin(phi), np.cos(phi)); tv = (np.cos(phi), np.sin(phi))
        else: n = (np.cos(phi), np.sin(phi)); tv = (-np.sin(phi), np.cos(phi))
        s = np.round(xs * n[0] + ys * n[1]).astype(int); t = np.round(xs * tv[0] + ys * tv[1]).astype(int)
        si = np.round(ix * n[0] + iy * n[1]).astype(int); ti = np.round(ix * tv[0] + iy * tv[1]).astype(int)
        s0, t0 = s.min(), t.min(); S_, T_ = s.max() - s0 + 1, t.max() - t0 + 1
        den = np.zeros((S_, T_), bool); den[s - s0, t - t0] = True
        num = np.zeros((S_, T_), bool)
        ok = (si >= s0) & (si < s0 + S_) & (ti >= t0) & (ti < t0 + T_)
        num[si[ok] - s0, ti[ok] - t0] = True
        num1 = num | np.roll(num, 1, 0) | np.roll(num, -1, 0)   # 線の上下 1 段の揺れを許す
        dcount = den.sum(1).astype(float)
        cover_rows = (num1 & den)
        frac = cover_rows.sum(1) / np.maximum(dcount, 1)
        lo = int(min_side * S_ / 1.0) if False else int(round(min_side))
        wmax = int(np.ceil(W_MAX_FULL / DS))
        for s1 in range(lo, S_ - lo):
            if frac[s1] < 0.05: continue
            for s2 in range(s1, min(S_ - lo, s1 + wmax + 1)):
                if s2 > s1 + 1 and frac[s1 + 1:s2].max() > INT_MAX: break
                if frac[s2] < 0.05: continue
                if dcount[s1] < 0.5 * dcount.max() or dcount[s2] < 0.5 * dcount.max(): continue
                uni = (cover_rows[s1] | cover_rows[s2]).sum() / max(min(dcount[s1], dcount[s2]), 1)
                sc = (uni, s2 - s1)
                if uni >= RHO and (best is None or sc > best[0]):
                    best = (sc, a, s1 + s0, s2 + s0, horizontal)
    return best


def split(reg, cut):
    """全縮尺の領域を、縮小で見つけた区切りで2つに割る"""
    (_, _), a, s1, s2, horizontal = cut
    phi = np.radians(a); h, w = reg.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / DS
    n = (-np.sin(phi), np.cos(phi)) if horizontal else (np.cos(phi), np.sin(phi))
    s = xx * n[0] + yy * n[1]
    return reg & (s <= s1 + 0.5), reg & (s >= s2 - 0.5)


def recurse(reg, ink, ink_s, short, depth, out):
    if depth >= MAX_DEPTH: out.append(reg); return
    reg_s = downsample(reg) & downsample(reg)  # 領域の縮小(どこかに入れば入る)
    min_side = MIN_SIDE * short / DS
    c = best_cut(reg_s, ink_s, True, min_side) or best_cut(reg_s, ink_s, False, min_side)
    if c is None: out.append(reg); return
    a, b = split(reg, c)
    if a.sum() == 0 or b.sum() == 0: out.append(reg); return
    recurse(a, ink, ink_s, short, depth + 1, out); recurse(b, ink, ink_s, short, depth + 1, out)


def base_rect(ink, sw):
    lab, n = ndimage.label(ink, np.ones((3, 3))); h, w = ink.shape
    big = [i + 1 for i, sl in enumerate(ndimage.find_objects(lab)) if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= 0.03 * min(h, w)]
    m = np.isin(lab, big); ys, xs = np.nonzero(m)
    reg = np.zeros((h, w), bool)
    if len(ys): reg[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return reg, m


def arm_G(img, sw, stats=None, use_r2=True):
    ink = img < 128; h, w = ink.shape
    reg, solid = base_rect(ink, sw)
    if not reg.any(): return []
    leaves = []; recurse(reg, solid, downsample(solid), min(h, w), 0, leaves)
    leaves = [l for l in leaves if l.sum() >= Q.MIN_AREA * h * w]
    nfb = 0
    if use_r2:
        r2 = M.arm_R2(img, sw); out = []
        for l in leaves:
            inside = [m for m in r2 if (m & l).sum() >= 0.8 * m.sum()]
            if len(inside) >= 2: out += inside; nfb += 1   # 葉の中に R2 のコマが2つ以上 → 割り切れない所として R2 に任せる
            else: out.append(l)
        leaves = out
    if stats is not None: stats.update(n_leaf=len(leaves), n_fallback=nfb)
    return leaves


# ---------- 作る段 ----------
def dev_job(dq):
    d, q = dq; g, img = M.load_dev(d, q); sw = Q.stroke_width(img); st = {}
    return d, q, g, M.arm_R2(img, sw), ARM(img, sw, st), st


def dev(tag):
    out = f"data/frames/q20_dev/{tag}/"; os.makedirs(out, exist_ok=True); ims = []
    with Pool(8) as p: res = p.map(dev_job, M.DEV)
    for d, q, g, r2, gg, st in res:
        print(q, "R2", len(r2), "G", len(gg), "同じ" if M.same(r2, gg) else "変わった", st)
        ims.append(np.vstack([cv2.resize(S.overlay(g, r2), (290, 410)), cv2.resize(S.overlay(g, gg), (290, 410))]))
    rows = [np.hstack(ims[i:i + 8] + [np.full_like(ims[0], 255)] * (8 - len(ims[i:i + 8]))) for i in range(0, len(ims), 8)]
    cv2.imwrite(out + "sheet.png", np.vstack(rows))


def syn_job(args):
    r, rhos = args
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    global RHO
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        for rho in rhos:
            RHO = rho; p = ARM(img, sw); row[f"G{rho}"] = Q.page_value(truth, p)[0]; row[f"nG{rho}"] = len(p)
        if len(rhos) == 1:
            p = M.arm_R2(img, sw); row["R2"] = Q.page_value(truth, p)[0]; row["nR2"] = len(p)
        out.append(row)
    return out


def syn(split_, rhos):
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, [(r, rhos) for r in Q.rows(split_)]) for x in ch]
    json.dump(rows, open(f"data/frames/q20_{split_}_rows.json", "w"))
    res = []
    for rho in rhos:
        meds = [np.median([r[f"G{rho}"] for r in rows if r["cut"] == c]) for c in T.CUTS]
        res.append((np.mean(meds), -rho, rho, meds))
        print(f"G ρ{rho}: 平均 {np.mean(meds):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)))
    if len(rhos) == 1:
        for c in T.CUTS:
            rr = [r for r in rows if r["cut"] == c]; k = f"G{rhos[0]}"
            print(f"  {c}: R2 {np.median([r['R2'] for r in rr]):.3f} / G {np.median([r[k] for r in rr]):.3f}"
                  f" | 多い頁 R2 {sum(r['nR2'] > r['n_true'] for r in rr)} G {sum(r['n' + k] > r['n_true'] for r in rr)}"
                  f" | 少ない頁 R2 {sum(r['nR2'] < r['n_true'] for r in rr)} G {sum(r['n' + k] < r['n_true'] for r in rr)} (頁 {len(rr)})")
    print("選んだ ρ:", sorted(res, reverse=True)[0][2])



# ---------- G 第2版: R2 を土台に、作り方の前提で足りない所だけ足す ----------
FILL_COVER = 0.5   # 基本枠の葉のうち、R2 のコマに覆われている割合がこれ未満なら足す
EDGE_INK = 0.5     # 足す区画・割った区画の周りのうち、枠の線(墨)の近くにある割合の下限
MIN_THICK_FILL = 0.06  # 足す区画の太さの下限(広いノドの帯 —— q17_09 で約 70px —— を捨てる)
MIN_THICK = 0.03   # 足す区画・割った区画の太さ(内接円の直径)の下限、短辺の割合(ノドの帯を捨てる。Q19: 横のノド ≈ 20px)


def thick(m):
    return 2 * ndimage.distance_transform_edt(m).max()


def edge_ink(m, solid, sw):
    ring = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ring &= ~m
    near = cv2.dilate(solid.astype(np.uint8), np.ones((2 * (sw + 4) + 1,) * 2, np.uint8)) > 0
    h, w = m.shape; border = np.zeros_like(m); border[:2] = border[-2:] = True; border[:, :2] = border[:, -2:] = True
    near |= border  # 頁の縁は線とみなす(断ち切り)
    return (ring & near).sum() / max(ring.sum(), 1)


def arm_G2(img, sw, stats=None):
    ink = img < 128; h, w = ink.shape
    reg, solid = base_rect(ink, sw)
    if not reg.any(): return []
    r2 = M.arm_R2(img, sw); ds = downsample(solid); short = min(h, w)
    # 3. R2 のコマの中を、端から端まで通る区切りで割る
    out = []; nsplit = 0
    for p in r2:
        leaves = []; recurse(p & reg if (p & reg).sum() > 0.5 * p.sum() else p, solid, ds, short, 0, leaves)
        leaves = [l for l in leaves if l.sum() >= Q.MIN_AREA * h * w and edge_ink(l, solid, sw) >= EDGE_INK and thick(l) >= MIN_THICK * short]
        if len(leaves) >= 2: out += leaves; nsplit += 1
        else: out.append(p)
    # 2. 基本枠の葉で、R2 のコマにほとんど覆われていないものを足す
    cov = np.zeros((h, w), bool)
    for p in out: cov |= p
    leaves = []; recurse(reg, solid, ds, short, 0, leaves); nfill = 0
    for l in leaves:
        if l.sum() < Q.MIN_AREA * h * w: continue
        if (l & cov).sum() >= FILL_COVER * l.sum(): continue
        add = l & ~cov
        lab, n = ndimage.label(add)
        if n == 0: continue
        sizes = ndimage.sum(add, lab, np.arange(1, n + 1)); big = lab == (1 + int(np.argmax(sizes)))
        if big.sum() < Q.MIN_AREA * h * w or edge_ink(big, solid, sw) < EDGE_INK or thick(big) < MIN_THICK_FILL * short: continue
        out.append(big); cov |= big; nfill += 1
    # 4. 区画の中に土台のコマが1つだけ、しかも区画より明らかに小さい(破片を回した長方形)→ 区画を取る(コマを大きく取る)
    nrep = 0
    for l in leaves:
        if l.sum() < Q.MIN_AREA * h * w or edge_ink(l, solid, sw) < EDGE_INK or thick(l) < MIN_THICK * short: continue
        inside = [k for k, m in enumerate(out) if (m & l).sum() >= INSIDE * m.sum()]
        crossing = [k for k, m in enumerate(out) if k not in inside and (m & l).sum() > 0.1 * l.sum()]
        if len(inside) == 1 and not crossing:
            m = out[inside[0]]; iou = (m & l).sum() / (m | l).sum()
            if iou < 0.9: out[inside[0]] = l | m; nrep += 1
    if stats is not None: stats.update(n=len(out), n_split=nsplit, n_fill=nfill, n_replace=nrep)
    return out


INSIDE = 0.6  # R2 のコマが区画に入っているとみなす割合


def arm_G3(img, sw, stats=None):
    """作り方の前提で割った区画を土台に。区画の中に R2 のコマが2つ以上入っていれば R2 に任せる(割り切れない所)"""
    ink = img < 128; h, w = ink.shape
    reg, solid = base_rect(ink, sw)
    if not reg.any(): return []
    short = min(h, w); leaves = []; recurse(reg, solid, downsample(solid), short, 0, leaves)
    leaves = [l for l in leaves if l.sum() >= Q.MIN_AREA * h * w and edge_ink(l, solid, sw) >= EDGE_INK and thick(l) >= MIN_THICK * short]
    r2 = M.arm_R2(img, sw); out = []; nfb = 0
    for l in leaves:
        inside = [m for m in r2 if (m & l).sum() >= INSIDE * m.sum()]
        if len(inside) >= 2: out += inside; nfb += 1
        else: out.append(l)
    if stats is not None: stats.update(n=len(out), n_leaf=len(leaves), n_fallback=nfb)
    return out


# ---------- 第6版: 原寸の区切り探し(線の破片をまとめて向き合う2本を探す)+ R2f(4辺に証拠のある成分だけ回す) ----------
OPT6 = {"replace": False, "fill_edge": 0.7}
SIDE_MIN = 0.25   # R2f: 矩形の4辺それぞれを本物の墨が覆う割合の下限
_LSD6 = None


def rotate_rects_f(ink, sw):
    """R.rotate_rects と同じ。ただし矩形の4辺それぞれに本物の墨が SIDE_MIN 以上あるときだけ回す"""
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy()
    k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None or min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < 0.05 * short: continue
        ys, xs = np.nonzero(lab[sl] == i); ys = ys + sl[0].start; xs = xs + sl[1].start
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)); box = cv2.boxPoints(rect)
        per = np.zeros((h, w), np.uint8); cv2.polylines(per, [np.round(box).astype(np.int32)], True, 1, 1)
        band = cv2.dilate(per, k) > 0
        if band[ys, xs].mean() < M.RECT_IN2: continue
        comp = np.zeros((h, w), np.uint8); comp[ys, xs] = 1; cd = cv2.dilate(comp, k) > 0
        sides = []
        for a in range(4):
            sm = np.zeros((h, w), np.uint8); cv2.line(sm, tuple(np.round(box[a]).astype(int)), tuple(np.round(box[(a + 1) % 4]).astype(int)), 1, 1)
            py, px = np.nonzero(sm); sides.append(cd[py, px].mean() if len(py) else 0)
        if min(sides) < SIDE_MIN or np.mean(sides) < R.RECT_COVER: continue
        cx, cy = rect[0]
        x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
        okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h); out[y2[okm], x2[okm]] = True
    return out


def arm_R2f(img, sw):
    ink = img < 128
    a = rotate_rects_f(ink, sw)
    line = M.join_ends2(a, sw)
    return M.regions(line, sw, evid=line & ~(a & ~ink))


def segments(solid):
    global _LSD6
    if _LSD6 is None: _LSD6 = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    sg = _LSD6.detect((255 - solid.astype(np.uint8) * 255))[0]
    if sg is None: return np.zeros((0, 4))
    sg = sg.reshape(-1, 4)
    L = np.hypot(sg[:, 2] - sg[:, 0], sg[:, 3] - sg[:, 1])
    return sg[L >= 10]


def lines_of(sg, horizontal):
    """破片を角度(±2°)と位置(±3px)でまとめて線にする。[(角度, 位置 s, [(t0, t1), ...])]"""
    out = []
    for x0, y0, x1, y1 in sg:
        a = np.degrees(np.arctan2(y1 - y0, x1 - x0))
        a = (a + 90) % 180 - 90
        if horizontal and abs(a) > 20: continue
        if not horizontal and abs(a) < 70: continue
        b = a if horizontal else (a - 90 if a > 0 else a + 90)   # 縦は垂直からのずれ
        phi = np.radians(b)
        if horizontal: n = (-np.sin(phi), np.cos(phi)); tv = (np.cos(phi), np.sin(phi))
        else: n = (np.cos(phi), np.sin(phi)); tv = (-np.sin(phi), np.cos(phi))
        sm = ((x0 + x1) / 2) * n[0] + ((y0 + y1) / 2) * n[1]
        t0 = x0 * tv[0] + y0 * tv[1]; t1 = x1 * tv[0] + y1 * tv[1]
        out.append((b, sm, min(t0, t1), max(t0, t1)))
    out.sort(key=lambda r: r[1]); cl = []
    for b, sm, t0, t1 in out:
        if cl and abs(sm - cl[-1]["s"]) <= 3 and abs(b - cl[-1]["b"]) <= 2:
            c = cl[-1]; c["iv"].append((t0, t1)); c["n"] += 1; c["s"] += (sm - c["s"]) / c["n"]
        else: cl.append({"b": b, "s": sm, "iv": [(t0, t1)], "n": 1})
    return cl


def union_len(iv, lo, hi):
    iv = sorted((max(a, lo), min(b, hi)) for a, b in iv if b > lo and a < hi)
    tot = 0; cur = None
    for a, b in iv:
        if cur is None or a > cur[1]: 
            if cur: tot += cur[1] - cur[0]
            cur = [a, b]
        else: cur[1] = max(cur[1], b)
    if cur: tot += cur[1] - cur[0]
    return tot


def best_cut6(reg, solid, horizontal, short, lines):
    ys, xs = np.nonzero(reg)
    if len(ys) == 0: return None
    best = None; L = MIN_SIDE * short
    for i, c1 in enumerate(lines):
        for c2 in lines[i:]:
            if c2["s"] - c1["s"] > W_MAX_FULL: break
            if abs(c2["b"] - c1["b"]) > 2: continue
            b = (c1["b"] + c2["b"]) / 2; phi = np.radians(b)
            if horizontal: n = (-np.sin(phi), np.cos(phi)); tv = (np.cos(phi), np.sin(phi))
            else: n = (np.cos(phi), np.sin(phi)); tv = (-np.sin(phi), np.cos(phi))
            s = xs * n[0] + ys * n[1]
            s1, s2 = c1["s"], c2["s"]
            if (s < s1 - L).sum() == 0 or s.min() > s1 - L or s.max() < s2 + L: continue
            band = (s >= s1 - 2) & (s <= s2 + 2)
            if band.sum() == 0: continue
            t = xs[band] * tv[0] + ys[band] * tv[1]; lo, hi = t.min(), t.max()
            if hi - lo < 0.5 * L: continue
            cov = union_len(c1["iv"] + (c2["iv"] if c2 is not c1 else []), lo, hi) / (hi - lo)
            if c2 is not c1 and s2 - s1 > 6:   # ノドの中は空(墨の割合)
                inner = (s > s1 + 3) & (s < s2 - 3)
                if inner.sum() and solid[ys[inner], xs[inner]].mean() > INT_MAX: continue
            sc = (round(cov, 3), s2 - s1)
            if cov >= RHO and (best is None or sc > best[0]): best = (sc, b, s1, s2, horizontal)
    return best


def split6(reg, cut):
    _, b, s1, s2, horizontal = cut
    phi = np.radians(b); h, w = reg.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = (-np.sin(phi), np.cos(phi)) if horizontal else (np.cos(phi), np.sin(phi))
    s = xx * n[0] + yy * n[1]
    return reg & (s <= s1), reg & (s >= s2)


def recurse6(reg, solid, short, depth, out, LH, LV):
    if depth >= MAX_DEPTH: out.append(reg); return
    c = best_cut6(reg, solid, True, short, LH) or best_cut6(reg, solid, False, short, LV)
    if c is None: out.append(reg); return
    a, b = split6(reg, c)
    if a.sum() == 0 or b.sum() == 0: out.append(reg); return
    recurse6(a, solid, short, depth + 1, out, LH, LV); recurse6(b, solid, short, depth + 1, out, LH, LV)


def layout_leaves(reg, solid, short):
    sg = segments(solid); LH = lines_of(sg, True); LV = lines_of(sg, False)
    out = []; recurse6(reg, solid, short, 0, out, LH, LV); return out


def arm_G6(img, sw, stats=None):
    """R2f を土台に、作り方の区切りで割る・覆われていない区画を足す・破片の小さい長方形を区画で置き換える"""
    ink = img < 128; h, w = ink.shape
    reg, solid = base_rect(ink, sw)
    if not reg.any(): return []
    short = min(h, w); base = arm_R2f(img, sw)
    ok = lambda l, th: l.sum() >= Q.MIN_AREA * h * w and edge_ink(l, solid, sw) >= EDGE_INK and thick(l) >= th * short
    out = []; nsplit = 0
    for p in base:
        lv = [l for l in layout_leaves(p, solid, short) if ok(l, MIN_THICK)]
        if len(lv) >= 2: out += lv; nsplit += 1
        else: out.append(p)
    leaves = [l for l in layout_leaves(reg, solid, short) if ok(l, MIN_THICK)]
    nrep = 0
    for l in (leaves if OPT6["replace"] else []):
        inside = [k for k, m in enumerate(out) if (m & l).sum() >= INSIDE * m.sum()]
        crossing = [k for k, m in enumerate(out) if k not in inside and (m & l).sum() > 0.1 * l.sum()]
        if len(inside) == 1 and not crossing:
            m = out[inside[0]]
            if (m & l).sum() / (m | l).sum() < 0.9: out[inside[0]] = l | m; nrep += 1
    cov = np.zeros((h, w), bool)
    for p in out: cov |= p
    nfill = 0
    for l in leaves:
        if (l & cov).sum() >= FILL_COVER * l.sum(): continue
        add = l & ~cov; lab, n = ndimage.label(add)
        if n == 0: continue
        sizes = ndimage.sum(add, lab, np.arange(1, n + 1)); big = lab == (1 + int(np.argmax(sizes)))
        if not ok(big, MIN_THICK_FILL) or edge_ink(big, solid, sw) < OPT6["fill_edge"]: continue
        out.append(big); cov |= big; nfill += 1
    if stats is not None: stats.update(n=len(out), n_split=nsplit, n_replace=nrep, n_fill=nfill, n_leaf=len(leaves))
    return out


def ic():
    def page(erase):
        h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
        rs = [(60, 60, 1388, 600), (60, 640, 717, 1200), (732, 640, 1388, 1200), (60, 1240, 486, 1988), (501, 1240, 947, 1988), (962, 1240, 1388, 1988)]
        for x0, y0, x1, y1 in rs: cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
        if erase:  # 区切りの途中 50% を消す(横のノドの上下の線と、縦のノドの左右の線)
            for y in (600, 640, 1200, 1240): cv2.line(img, (395, y), (1055, y), 255, 9)
            for x in (717, 732): cv2.line(img, (x, 780), (x, 1060), 255, 9)
            for x in (486, 501, 947, 962): cv2.line(img, (x, 1427), (x, 1801), 255, 9)
        return img, [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) for x0, y0, x1, y1 in rs]
    for name, er in (("IC2-1 3段6コマ", False), ("IC2-2 区切りの途中 50% を消す", True)):
        img, polys = page(er); sw = Q.stroke_width(img); st = {}
        pred = ARM(img, sw, st); v, _ = Q.page_value(Q.truth_masks(polys, img.shape), pred)
        print(f"{name}: 推し量り {len(pred)} / 値 {v:.4f} {st} → {'合' if len(pred) == 6 and v >= 0.99 else '外れ'}")


ARM = arm_G6

if __name__ == "__main__":
    m = sys.argv[1]
    if m == "dev": dev(sys.argv[2])
    elif m == "tune": syn("tune", (0.3, 0.4, 0.5, 0.6, 0.7))
    elif m == "check": syn("check", (float(sys.argv[2]),))
    elif m == "ic": ic()
