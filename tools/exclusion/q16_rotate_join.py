"""Q16(登録 doc/q16_panel_frame_completion_rotate_and_join_registration_20261123.md)。
使い方: q16_rotate_join.py ic | tune | check D THETA | author D THETA
腕 R = 長方形の成分は中点まわりに 180° 回して重ね、残りは切れた端点どうしを延ばしてふさぐ"""
import sys, os, json
from collections import deque
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
from skimage.morphology import skeletonize
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T

RECT_IN, RECT_COVER = 0.90, 0.50
GRID_D = (0.02, 0.05, 0.1, 0.2); GRID_T = (15, 30)
K8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def rotate_rects(ink, sw, stats=None):
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy(); objs = ndimage.find_objects(lab); nrect = 0
    for i, sl in enumerate(objs, 1):
        if sl is None: continue
        if min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < 0.05 * short: continue
        ys, xs = np.nonzero(lab[sl] == i); ys = ys + sl[0].start; xs = xs + sl[1].start
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        box = cv2.boxPoints(rect)
        per = np.zeros((h, w), np.uint8); cv2.polylines(per, [np.round(box).astype(np.int32)], True, 1, 1)
        band = cv2.dilate(per, np.ones((2 * (sw + 3) + 1,) * 2, np.uint8)) > 0
        f_in = band[ys, xs].mean()
        comp = np.zeros((h, w), np.uint8); comp[ys, xs] = 1
        compd = cv2.dilate(comp, np.ones((2 * (sw + 3) + 1,) * 2, np.uint8)) > 0
        pys, pxs = np.nonzero(per); cover = compd[pys, pxs].mean()
        if f_in >= RECT_IN and cover >= RECT_COVER:
            cx, cy = rect[0]
            x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
            ok = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
            out[y2[ok], x2[ok]] = True; nrect += 1
    if stats is not None: stats["n_rect"] = nrect
    return out


def endpoints(sk):
    h, w = sk.shape
    nb = ndimage.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - sk
    ends = np.argwhere(sk & (nb == 1)); junc = sk & (nb >= 3)
    res = []
    for y, x in ends:
        seen = {(y, x)}; q = deque([(y, x, 0)]); pts = []; spur = False
        while q:
            cy, cx, d = q.popleft()
            if d > 0: pts.append((cy, cx))
            if junc[cy, cx] and d <= 10: spur = True; break
            if d >= 15: continue
            for dy, dx in K8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and sk[ny, nx] and (ny, nx) not in seen:
                    seen.add((ny, nx)); q.append((ny, nx, d + 1))
        if spur or len(pts) < 5: continue
        m = np.mean(pts, 0); v = np.array([y, x], float) - m
        if np.linalg.norm(v) < 1e-6: continue
        res.append((np.array([y, x], float), v / np.linalg.norm(v)))
    return res


def join_ends(ink, sw, D, theta, stats=None):
    h, w = ink.shape; lim = D * min(h, w); ct = np.cos(np.radians(theta))
    sk = skeletonize(ink)
    E = endpoints(sk); out = ink.copy().astype(np.uint8); used = set(); pairs = []
    for i in range(len(E)):
        for j in range(i + 1, len(E)):
            pi, di = E[i]; pj, dj = E[j]; v = pj - pi; L = np.linalg.norm(v)
            if L < 1 or L > lim: continue
            u = v / L
            if di @ u >= ct and dj @ (-u) >= ct: pairs.append((L, i, j))
    nj = 0
    for L, i, j in sorted(pairs):
        if i in used or j in used: continue
        used |= {i, j}; nj += 1
        cv2.line(out, (int(E[i][0][1]), int(E[i][0][0])), (int(E[j][0][1]), int(E[j][0][0])), 1, sw)
    ne = 0
    for k, (p, d) in enumerate(E):
        if k in used: continue
        q = p.copy(); hit = False; t = 0
        while t < lim:
            q = q + d; t += 1
            y, x = int(round(q[0])), int(round(q[1]))
            if not (0 <= y < h and 0 <= x < w): hit = True; break
            if t > sw + 2 and ink[y, x]: hit = True; break
        if hit:
            ne += 1
            cv2.line(out, (int(p[1]), int(p[0])), (int(np.clip(q[1], 0, w - 1)), int(np.clip(q[0], 0, h - 1))), 1, sw)
    if stats is not None: stats.update(n_end=len(E), n_join=nj, n_ext=ne)
    return out > 0


def arm_R(img, sw, D, theta, stats=None):
    ink = img < 128; h, w = ink.shape
    line = join_ends(rotate_rects(ink, sw, stats), sw, D, theta, stats)
    line[0, :] = line[-1, :] = line[:, 0] = line[:, -1] = True
    lab, n = ndimage.label(~line)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    regs = []
    for i in range(1, n + 1):
        if sizes[i - 1] < Q.MIN_AREA * h * w: continue
        m = lab == i
        if m[1].any() and m[-2].any() and m[:, 1].any() and m[:, -2].any(): continue  # 四辺に触れる区画(追補2)
        regs.append(m)
    keep = []
    for m in regs:
        f = ndimage.binary_fill_holes(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        if any((f & o).any() for o in regs if o is not m): continue
        keep.append(m)
    return Q.grow(keep, sw)


def syn_job(args):
    r, combos = args
    fr, _, polys = Q.load_page(r)
    truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "year": r["year_label"], "n_true": len(truth)}
        for D, th in combos:
            st = {}; pred = arm_R(img, sw, D, th, st)
            row[f"R D{D} t{th}"] = Q.page_value(truth, pred)[0]; row[f"n D{D} t{th}"] = len(pred); row[f"st D{D} t{th}"] = st
        if len(combos) == 1:
            f1 = Q.arm_F1(img)
            row["F1"] = Q.page_value(truth, Q.grow(f1, sw))[0]; row["n_F1"] = len(f1)
            f3 = Q.grow(T.arm_F3(img, 1.0, 0.5, f1), sw); row["F3"] = Q.page_value(truth, f3)[0]
        out.append(row)
    return out


def rect_img(gap=False, slant=False):
    h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
    rects = [(60, 60, 1388, 700), (60, 740, 700, 1400), (740, 740, 1388, 1400), (60, 1440, 700, 1988), (740, 1440, 1388, 1988)]
    polys = []
    for k, (x0, y0, x1, y1) in enumerate(rects):
        if slant and k == 0:
            P = np.array([[x0, y0], [x1, y0], [x1, y1 - 80], [x0, y1]], float)
            cv2.polylines(img, [P[:3].astype(np.int32)], False, 0, 3); cv2.line(img, (x0, y0), (x0, y1), 0, 3)
            a, b = P[2], P[3]
            for s in range(4):
                t0, t1 = s / 4, (s + 1) / 4
                p0 = a + (b - a) * t0; p1 = a + (b - a) * t1
                L = np.linalg.norm(b - a); g = 10 / L
                cv2.line(img, tuple(np.round(p0 + (b - a) * (g if s else 0)).astype(int)), tuple(np.round(p1 - (b - a) * (g if s < 3 else 0)).astype(int)), 0, 3)
            polys.append(P); continue
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
        if gap:
            L = y1 - y0; cv2.line(img, (x1, int(y0 + 0.35 * L)), (x1, int(y0 + 0.65 * L)), 255, 9)
        polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    return img, polys


def ic():
    for name, kw, need in (("IC1 切らない", {}, 0.99), ("IC2 右辺の真ん中 30% を消す", {"gap": True}, 0.99), ("IC3 斜めの下辺を4破片", {"slant": True}, 0.95)):
        img, polys = rect_img(**kw); truth = Q.truth_masks(polys, img.shape); sw = Q.stroke_width(img)
        for D in GRID_D:
            for th in GRID_T:
                st = {}; pred = arm_R(img, sw, D, th, st)
                Tm = np.array([t.ravel() for t in truth]); P = np.array([p.ravel() for p in pred]) if pred else np.zeros((0, Tm.shape[1]))
                if len(P):
                    inter = Tm.astype(float) @ P.T.astype(float); iou = inter / (Tm.sum(1)[:, None] + P.sum(1)[None] - inter)
                    rr, cc = Q.linear_sum_assignment(-iou); mins = iou[rr, cc].min(); first = iou[0].max()
                else: mins = first = 0
                ok = (len(pred) == 5 and mins >= need) if name[:3] != "IC3" else first >= need
                print(f"{name} D{D} θ{th}: 推し量り {len(pred)} / 最小 IoU {mins:.4f} / コマ1 {first:.4f} {st} → {'合' if ok else '外れ'}")


def main():
    mode = sys.argv[1]
    if mode == "ic": return ic()
    if mode in ("tune", "check"):
        combos = [(D, t) for D in GRID_D for t in GRID_T] if mode == "tune" else [(float(sys.argv[2]), int(sys.argv[3]))]
        with Pool(8) as p:
            rows = [x for ch in p.imap_unordered(syn_job, [(r, combos) for r in Q.rows(mode)]) for x in ch]
        json.dump(rows, open(f"data/frames/q16_{mode}_rows.json", "w"))
        res = []
        for D, t in combos:
            k = f"R D{D} t{t}"
            meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
            res.append((np.mean(meds), -D, -t, k, meds))
        res.sort(reverse=True)
        print("頁数", {c: sum(r["cut"] == c for r in rows) for c in T.CUTS})
        print("| 組 | 平均 | " + " | ".join(T.CUTS) + " |")
        for m, _, _, k, meds in res: print(f"| {k} | {m:.4f} | " + " | ".join(f"{x:.3f}" for x in meds) + " |")
        if mode == "tune": print("選んだ組:", res[0][3])
        else:
            k = res[0][3]
            for c in T.CUTS:
                rr = [r for r in rows if r["cut"] == c]
                print(f"{c}: R {np.median([r[k] for r in rr]):.3f} / F1 {np.median([r['F1'] for r in rr]):.3f} / F3 {np.median([r['F3'] for r in rr]):.3f}"
                      f" | R が少ない頁 {sum(r['n ' + k[2:]] < r['n_true'] for r in rr)} / F1 が少ない頁 {sum(r['n_F1'] < r['n_true'] for r in rr)}  (頁 {len(rr)})")
        return
    if mode == "author": return author(float(sys.argv[2]), int(sys.argv[3]))


def author(D, th):
    import q15_switch as S
    IMG = "data/frames/q15_hearing/img/"; OUT = "data/frames/q16_hearing/"; os.makedirs(OUT + "img", exist_ok=True)
    log = []
    for q in ("q12_01", "q12_02", "q12_03", "q12_04", "q12_06", "q12_07", "q12_08", "q12_09", "q12_10"):
        gray = cv2.imread(IMG + f"{q}_layer.png", 0); img = np.where(gray < 128, 0, 255).astype(np.uint8)
        sw = Q.stroke_width(img); st = {}; pred = arm_R(img, sw, D, th, st)
        cv2.imwrite(OUT + f"img/{q}_layer.png", gray); cv2.imwrite(OUT + f"img/{q}_r.png", S.overlay(gray, pred))
        log.append({"q": q, "n": len(pred), **st})
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    for r in log: print(r)


if __name__ == "__main__":
    main()
