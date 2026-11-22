"""Q13 段2 の合成の点検(登録 doc/q13_panel_region_from_frame_layer_registration_20261122.md、追補1・2)。

使い方:
  q13_panels.py ic3                     # 手で書いた矩形5コマ(器具の点検)
  q13_panels.py tune                    # 調整の組だけ: F2 の (E, τ) の格子。点検の組は開かない
  q13_panels.py check E TAU             # 点検の組: 固定した (E, τ) で全部の腕 × 削り方
材料: data/census/q13_synthetic_frames_20261122/(枠の画・本当のコマの多角形・絵の画)。出力 data/frames/q13_*
削り方 c0〜c4 は登録の表のとおり(種 20261122 + 頁番号)。腕 B0 / B1 / F1 / F2。
"""
import csv, sys, random, json, hashlib, argparse
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np, cv2
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "../lineart/tools/pair_extraction")
D = "data/census/q13_synthetic_frames_20261122/"
PAGES = "data/census/q13_synthetic_frames_pages_20261122.csv"
SEED = 20261122
CUTS = ("c0", "c1", "c2", "c3", "c4")
ARMS = ("B0", "B1", "F1", "F2")
MIN_AREA = 0.005  # 頁の 0.5%(登録)


# ---------- 材料 ----------
def load_page(r):
    # 届いた画は Q9 の二値の決まり(線 = 255・地 = 0)。この器具は白地に黒の線で扱うので反転する
    fr = 255 - cv2.imread(D + r["frame_file"], cv2.IMREAD_GRAYSCALE)
    art = 255 - cv2.imread(D + r["art_file"], cv2.IMREAD_GRAYSCALE) if r["art_file"] else None
    polys = []
    for p in csv.DictReader(open(D + r["panels_file"])):
        polys.append(np.array([[float(v) for v in xy.split(",")] for xy in p["vertices_small"].split(";")]))
    return fr, art, polys


def truth_masks(polys, shape):
    out = []
    for P in polys:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [np.round(P).astype(np.int32)], 1)
        out.append(m.astype(bool))
    return out


# ---------- 削り方(器具) ----------
def edges_of(polys):
    for P in polys:
        for i in range(len(P)):
            yield P[i], P[(i + 1) % len(P)]


def erase_seg(img, a, b, w):
    cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 255, int(w))


def cut(fr, art, polys, kind, rng, sw):
    img = fr.copy(); h, w = img.shape; band = sw + 4
    if kind in ("c1", "c4"):
        for a, b in edges_of(polys):
            if rng.random() < 0.3:
                L = np.linalg.norm(b - a)
                if L < 1: continue
                f = rng.uniform(0.05, 0.20); s = rng.uniform(0, 1 - f)
                erase_seg(img, a + (b - a) * s, a + (b - a) * (s + f), band)
    if kind == "c2":
        short = min(h, w); cand = []
        for a, b in edges_of(polys):
            inside = all(0 <= p[0] < w and 0 <= p[1] < h for p in (a, b))
            if not inside: continue
            d = b - a
            if abs(d[1]) <= abs(d[0]) * np.tan(np.radians(5)):  # 横の辺
                y = (a[1] + b[1]) / 2
                if min(y, h - y) < 0.15 * short: cand.append((a, b))
            elif abs(d[0]) <= abs(d[1]) * np.tan(np.radians(5)):  # 縦の辺
                x = (a[0] + b[0]) / 2
                if min(x, w - x) < 0.15 * short: cand.append((a, b))
        if not cand: return None  # この頁は c2 を作れない(数える)
        a, b = cand[rng.randrange(len(cand))]
        erase_seg(img, a, b, band)
    if kind in ("c3", "c4"):
        if art is None: return None  # 清書の層が無い頁(数える)
        m = cv2.dilate((art < 128).astype(np.uint8), np.ones((15, 15), np.uint8))  # 7px 太らせる
        img[m > 0] = 255
    return img


def stroke_width(fr):
    ink = fr < 128
    dt = ndimage.distance_transform_edt(ink)
    sk = dt[ink]
    return max(1, int(round(2 * np.median(sk[sk > 0]))))  # 太さの見積もり(消す帯の幅だけに使う)


# ---------- 腕 ----------
def arm_B0(img):
    ys, xs = np.nonzero(img < 128)
    m = np.zeros(img.shape, bool)
    if len(ys): m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return [m] if len(ys) else []


_B1 = None
def arm_B1(img):
    global _B1
    if _B1 is None:
        import extract_psd_line_koma_regions as X
        ap = argparse.Namespace(detect_long_side=1600, ink_thresh=190, min_line_length_frac=0.06, border_close_px=8,
                                max_border_thickness_radius=4.0, min_divider_span_frac=0.7, max_split_depth=6,
                                min_panel_area_ratio=0.01, min_panel_dim_frac=0.06)
        _B1 = (X, ap)
    X, ap = _B1
    panels, _, _ = X.detect_panels(img, ap)
    out = []
    for p in panels:
        m = np.zeros(img.shape, bool); m[p["y0"]:p["y1"], p["x0"]:p["x1"]] = True; out.append(m)
    return out


def regions_enclosed(line, min_area, border_ok=False, min_r=0.0):
    lab, n = ndimage.label(~line)
    h, w = line.shape; out = []
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    for i in range(1, n + 1):
        if sizes[i - 1] < min_area * h * w: continue
        if not border_ok and i in edge: continue
        out.append(lab == i)
    return out, lab


def arm_F1(img):
    ink = img < 128
    closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
    return regions_enclosed(closed, MIN_AREA)[0]


_LSD = None
def long_segments(img):
    global _LSD
    if _LSD is None: _LSD = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = _LSD.detect(img)[0]
    if segs is None: return []
    h, w = img.shape; mn = 0.05 * min(h, w)
    segs = segs.reshape(-1, 4)
    return [s for s in segs if np.hypot(s[2] - s[0], s[3] - s[1]) >= mn]


def extensions(img, E):
    """長い線分を両方向へ延ばす。墨か頁の縁に当たったら止め、上限 E(短辺の割合)で当たらなければ捨てる"""
    ink = img < 128; h, w = img.shape; lim = E * min(h, w)
    ext = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in long_segments(img):
        d = np.array([x1 - x0, y1 - y0]); d /= np.linalg.norm(d)
        for start, dirv in ((np.array([x1, y1]), d), (np.array([x0, y0]), -d)):
            p = start.copy(); t = 0.0; left_own = False; path = []
            while True:
                p = p + dirv; t += 1
                xi, yi = int(round(p[0])), int(round(p[1]))
                if not (0 <= xi < w and 0 <= yi < h):
                    if left_own: hit = True
                    else: hit = False
                    break
                if ink[yi, xi]:
                    if left_own: hit = True; break
                    continue  # まだ自分の線の中
                left_own = True; path.append((xi, yi))
                if len(path) > lim: hit = False; break
            if hit and path:
                cv2.line(ext, path[0], path[-1], 1, 2)
    return ext > 0


def arm_F2(img, E, tau, ext=None):
    ink = img < 128; h, w = img.shape
    if ext is None: ext = extensions(img, E)
    line = ink | ext
    lab, n = ndimage.label(~line)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = {i for i in range(1, n + 1) if sizes[i - 1] >= 0.0005 * h * w}  # 結ぶ前の細片は捨てる(器具)
    # 隣り合う区画: 線の画素(墨 ∪ 延長)で、両側の区画に 2px 以内で接するもの。その墨の割合 < τ なら結ぶ
    parent = {i: i for i in keep}
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    k = np.ones((5, 5), np.uint8)
    ys, xs = np.nonzero(line)
    pad = np.pad(lab, 2)
    near = np.stack([pad[ys + dy + 2, xs + dx + 2] for dy in range(-2, 3) for dx in range(-2, 3)], 1)
    kl = np.zeros(n + 1, bool); kl[list(keep)] = True
    near = np.where(kl[near], near, 0)
    S = np.sort(near, 1)
    cnt = ((np.diff(S, axis=1) != 0) & (S[:, 1:] > 0)).sum(1) + (S[:, 0] > 0)
    sel = cnt == 2
    A = np.where(S[sel] > 0, S[sel], n + 1).min(1); B = S[sel].max(1); iv = ink[ys[sel], xs[sel]]
    key = A.astype(np.int64) * (n + 2) + B
    uk, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv); nink = np.bincount(inv, weights=iv)
    pair_ink = {(int(k // (n + 2)), int(k % (n + 2))): (nink[i], tot[i]) for i, k in enumerate(uk)}
    for (a, b), (ni, nt) in pair_ink.items():
        if nt >= 3 and ni / nt < tau:
            ra, rb = find(a), find(b)
            if ra != rb: parent[ra] = rb
    groups = defaultdict(list)
    for i in keep: groups[find(i)].append(i)
    out = []
    short = min(h, w)
    for g in groups.values():
        m = np.isin(lab, g)
        if m.sum() < MIN_AREA * h * w: continue
        # 周の墨の割合(頁の縁は墨に数えない)
        ring = cv2.dilate(m.astype(np.uint8), k) .astype(bool) & ~m
        if ring.sum() == 0: continue
        if (ink & ring).sum() / ring.sum() < tau: continue
        out.append(m)
    return out


def grow(pred, sw):
    """領域の腕(F1・F2)は線の内側を返す。本当の多角形は線の中心なので、太さの半分 + 1 だけ太らせて揃える。
    IC3 の外れ(0.98)から足した器具の直し(原稿の値の前。規律9-5)。B0・B1 は矩形の定義のまま"""
    r = sw // 2 + 1; k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return [cv2.dilate(m.astype(np.uint8), k) > 0 for m in pred]


# ---------- 値 ----------
def page_value(truth, pred):
    if not truth: return np.nan, 0
    if not pred: return 0.0, 0
    T = np.array([t.ravel() for t in truth], bool); P = np.array([p.ravel() for p in pred], bool)
    inter = T.astype(np.float32) @ P.T.astype(np.float32)
    area_t = T.sum(1)[:, None]; area_p = P.sum(1)[None, :]
    iou = inter / np.maximum(area_t + area_p - inter, 1)
    r, c = linear_sum_assignment(-iou)
    return float(iou[r, c].sum() / max(len(truth), len(pred))), int(len(truth) == len(pred))


# ---------- 走らせ方 ----------
def rows(split):
    return [r for r in csv.DictReader(open(PAGES)) if r["status"] == "描いた" and r["split"] == split]


def page_job(args):
    r, mode, grid = args
    fr, art, polys = load_page(r)
    truth = truth_masks(polys, fr.shape); sw = stroke_width(fr)
    idx = int(r["q"].split("_")[1]); out = []
    for ci, ck in enumerate(CUTS):
        img = cut(fr, art, polys, ck, random.Random(SEED + 1000 * idx + ci), sw)
        if img is None:
            out.append({"q": r["q"], "cut": ck, "arm": "-", "skip": "c2 の辺なし" if ck == "c2" else "清書の層なし"}); continue
        if mode == "tune":
            for E in grid["E"]:
                ext = extensions(img, E)
                for tau in grid["tau"]:
                    v, nc = page_value(truth, grow(arm_F2(img, E, tau, ext), sw))
                    out.append({"q": r["q"], "cut": ck, "arm": f"F2 E{E} t{tau}", "v": v, "n_ok": nc})
        else:
            E, tau = grid
            for a in ARMS:
                pred = {"B0": arm_B0, "B1": arm_B1}[a](img) if a in ("B0", "B1") else grow(arm_F1(img) if a == "F1" else arm_F2(img, E, tau), sw)
                v, nc = page_value(truth, pred)
                out.append({"q": r["q"], "cut": ck, "arm": a, "v": v, "n_ok": nc, "n_true": len(truth), "n_pred": len(pred),
                            "year": r["year_label"]})
    return out


def ic3():
    h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
    rects = [(60, 60, 1388, 700), (60, 740, 700, 1400), (740, 740, 1388, 1400), (60, 1440, 700, 1988), (740, 1440, 1388, 1988)]
    polys = []
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3)
        polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    truth = truth_masks(polys, img.shape)
    pred = grow(arm_F1(img), stroke_width(img))
    T = np.array([t.ravel() for t in truth]); P = np.array([p.ravel() for p in pred])
    inter = T.astype(float) @ P.T.astype(float); iou = inter / (T.sum(1)[:, None] + P.sum(1)[None] - inter)
    r, c = linear_sum_assignment(-iou)
    print(f"IC3: 本当 5 / F1 {len(pred)} / 対応の IoU " + ", ".join(f"{x:.4f}" for x in iou[r, c]))
    print("IC3", "合" if len(pred) == 5 and iou[r, c].min() >= 0.99 else "外れ")


def main():
    mode = sys.argv[1]
    print("sha256", PAGES.split("/")[-1], hashlib.sha256(open(PAGES, "rb").read()).hexdigest()[:16])
    if mode == "ic3": return ic3()
    if mode == "tune":
        grid = {"E": (0.05, 0.1, 0.2, 0.4, 1.0), "tau": (0.3, 0.4, 0.5, 0.6, 0.7)}
        R = rows("tune"); out_path = "data/frames/q13_tune_rows.jsonl"
    else:
        grid = (float(sys.argv[2]), float(sys.argv[3])); R = rows("check"); out_path = "data/frames/q13_check_rows.jsonl"
    print(f"{mode}: 頁 {len(R)}")
    with Pool(8) as pool:
        res = [x for chunk in pool.imap_unordered(page_job, [(r, mode, grid) for r in R]) for x in chunk]
    with open(out_path, "w") as f:
        for x in res: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("書いた", out_path, len(res))


if __name__ == "__main__":
    main()
