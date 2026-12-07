"""PC16 コマの中の面(登録 doc/pc16_register_faces_in_panels_order3_20261208.md)。
面 = (塗りの層の領域 ∩ コマの塊)の 8連結成分。層ごと。下限の面積は既定で使わない(floor=None)。

  checkL : 器具の点検(棒)。L の 20頁を L の入力・L の定義(コマ = 表示のフォルダーのマスクの 8連結の島、
           下限 6,000)で回し、L の面 1,088(`../lineart-fill-region/results/l45_faces_other_works_20261203.json`)と
           面の鍵・面積・in_line・support・leak を照らす。食い違いが 0 でなければ止まる。
"""
import sys, os, csv, json, collections
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def faces_in_panels(line, panels, fills, floor=None, cut=None):
    """line: 線の bool(画布)/ panels: [コマの bool] / fills: [(kind, layer_id, bool)]。
    -> 面の dict の列。floor 未満は cut に数えて落とす(floor=None なら落とさない)。"""
    cut = cut if cut is not None else collections.Counter()
    out = []
    for ki, K in enumerate(panels):
        ys, xs = np.where(K)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Kc, Lc = K[y0:y1, x0:x1], line[y0:y1, x0:x1]
        near = cv2.dilate(Lc.astype(np.uint8), K3) > 0
        free = (~Lc & Kc).astype(np.uint8)
        _, lab = cv2.connectedComponents(free, connectivity=4)
        Kedge = Kc & ~(cv2.erode(Kc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        for kind, lid, M in fills:
            m = M[y0:y1, x0:x1] & Kc
            if not m.any():
                continue
            n, cl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                a = int(st[i, cv2.CC_STAT_AREA])
                if floor is not None and a < floor:
                    cut[f"{kind} 小片(< {floor})"] += 1
                    continue
                F = cl == i
                edge = F & ~(cv2.erode(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                lf = lab[F & (free > 0)]
                lf = lf[lf > 0]
                comp = int((lab == np.bincount(lf).argmax()).sum()) if lf.size else 0
                bx, by, bw, bh = (int(v) for v in st[i, :4])
                out.append(dict(kind=kind, layer=lid, koma=ki, box=[int(y0), int(y1), int(x0), int(x1)], comp=i,
                                area=a, bbox=[int(x0) + bx, int(y0) + by, int(x0) + bx + bw, int(y0) + by + bh],
                                touches_panel_edge=bool((F & Kedge).any()),
                                in_line=float((F & Lc).sum() / a),
                                support=float((edge & near).sum() / max(1, edge.sum())), leak=float(comp / a)))
    return out


def checkL():
    sys.path.insert(0, os.path.join(ROOT, "../lineart-fill-region/tools/evaluation"))
    import l45_faces_other_works_20261203 as L45
    ref = json.load(open(os.path.join(ROOT, "../lineart-fill-region/results/l45_faces_other_works_20261203.json")))
    rows, meta = L45.page_meta()
    mine, cutL, cutM = [], collections.Counter(), collections.Counter()
    for pid in sorted(meta):
        line, koma, fills, c = L45.load_page(pid, rows)
        cutL += c
        fs = faces_in_panels(line, koma, fills, floor=L45.FLOOR, cut=cutM)
        for f in fs: f["pid"] = pid
        mine += fs
        print(pid, "面", len(fs), flush=True)
    key = lambda f: (f["pid"], f["layer"], f["koma"], f["comp"])
    A = {key(f): f for f in ref}; B = {key(f): f for f in mine}
    only_ref, only_mine = set(A) - set(B), set(B) - set(A)
    diff = collections.Counter()
    for k in set(A) & set(B):
        for col in ("kind", "area", "box"):
            if A[k][col] != B[k][col]: diff[col] += 1
        for col in ("in_line", "support", "leak"):
            if abs(A[k][col] - B[k][col]) > 1e-9: diff[col] += 1
    print(f"\nL の面 {len(ref)} / PC の面 {len(mine)} / L にだけ {len(only_ref)} / PC にだけ {len(only_mine)} / 値の食い違い {dict(diff)}")
    print("小片で落とした数(L の印字の列と同じ定義): PC", dict(cutM))
    ok = not only_ref and not only_mine and not diff and len(ref) == len(mine)
    print("器具の点検:", "食い違い 0(通った)" if ok else "食い違いあり(止まる)")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["checkL"]:
        sys.exit(0 if checkL() else 1)
