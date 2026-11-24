"""Q24 の後の診断: 腕の当たる所が食い違って閉じなかったコの字(R4)を、作者の答えが上がった頁・下がった頁で比べる。
R3u・R4 の器具は変えない。出力 data/frames/q25_diag/(追跡しない)"""
import sys, os, json
import numpy as np, cv2
from scipy import ndimage
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q16_rotate_join as R, q18_r2 as M, q23_r3 as R3, q15_switch as S

OUT = "data/frames/q25_diag/"
PAGES = {"q20_08": "下がった", "q20_13": "下がった", "q22_128": "下がった", "q12_09": "上がった", "q17_08": "上がった", "q22_133": "上がった"}


def pieces(ink, sw):
    """R4 と同じ手順で、コの字ごとの形を返す"""
    h, w = ink.shape; short = min(h, w)
    lab, n = ndimage.label(ink, np.ones((3, 3)))
    out = ink.copy(); k = np.ones((2 * (sw + 3) + 1,) * 2, np.uint8); us = []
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
        if sum(fl) >= 3:
            cx, cy = rect[0]; x2 = np.round(2 * cx - xs).astype(int); y2 = np.round(2 * cy - ys).astype(int)
            okm = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h); out[y2[okm], x2[okm]] = True
        elif R3.adjacent_pair(fl):
            a = next(a for a in range(4) if fl[a] and fl[(a + 1) % 4]); us.append((i, box, a, xs, ys, cd, rect))
    res = []
    for i, box, a, xs, ys, cd, rect in us:
        b = (a + 1) % 4; arms = []
        closed = np.linalg.norm(box[b] - box[a])
        for v, far in ((box[a], box[(a + 3) % 4]), (box[b], box[(b + 1) % 4])):
            u = far - v; L = np.linalg.norm(u); u = u / L
            nrm = np.array([-u[1], u[0]]); P = np.stack([xs, ys], 1) - v
            near = np.abs(P @ nrm) <= sw + 5
            tip = float((P[near] @ u).max()) if near.any() else 0.0
            t = tip; hit = None; what = "頁の端"
            while t < h + w:
                t += 1; x, y = v + u * t; xi, yi = int(round(x)), int(round(y))
                if not (0 <= xi < w and 0 <= yi < h): hit = t - 1; break
                if out[yi, xi] and not cd[yi, xi]: hit = t; what = "墨" if ink[yi, xi] else "回した写し"; break
            arms.append({"tip": round(tip), "hit": round(hit if hit is not None else t), "what": what, "box_len": round(L)})
        res.append({"comp": i, "closed_side": round(closed), "arm_box_len": arms[0]["box_len"], "arms": arms,
                    "diff": abs(arms[0]["hit"] - arms[1]["hit"]), "tips": [arms[0]["tip"], arms[1]["tip"]],
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); rep = {}
    for q, dirn in PAGES.items():
        g = cv2.imread(f"data/frames/q24_hearing/img/{q}_layer.png", 0); ink = g < 128
        sw = Q.stroke_width(np.where(ink, 0, 255).astype(np.uint8)); short = min(ink.shape)
        ps = pieces(ink, sw); rep[q] = ps
        print(f"== {q}({dirn})")
        for p in ps:
            mis = p["diff"] > 0.05 * short
            print(f"  成分{p['comp']} {'食い違い' if mis else '閉じる'} 閉じた辺 {p['closed_side']} 腕(箱) {p['arm_box_len']} 腕の先 {p['tips']} 当たる {[(a['hit'], a['what']) for a in p['arms']]} 差 {p['diff']} 箱 {p['bbox']}")
        vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for p in ps:
            x0, y0, x1, y1 = p["bbox"]; col = (0, 0, 255) if p["diff"] > 0.05 * short else (0, 160, 0)
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 4); cv2.putText(vis, str(p["comp"]), (x0 + 10, y0 + 50), 0, 1.6, col, 4)
        cv2.imwrite(OUT + f"{q}_u.png", vis)
    json.dump(rep, open(OUT + "report.json", "w"), ensure_ascii=False, indent=1)
