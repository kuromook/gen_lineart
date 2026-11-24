"""分けすぎの診断(作者が「結合すべき」と言った区画の組)。R2 の器具は変えず、線が生まれた段を記録する。
各区画の組について、隔てる線の画素の出所(元の墨 / 回転の写し / 同じ直線の結び / 角の結び / 一般の結び / 延長)を数え、
色分けの画を data/frames/q23_diag/ に出す(追跡しない)。
"""
import sys, os, inspect, json
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q18_r2 as M, q16_rotate_join as R

OUT = "data/frames/q23_diag/"
KIND = {73: "col", 93: "corner", 98: "gen", 113: "ext"}  # q18_r2.join_ends2 の cv2.line の行
SRC = ["ink", "rot", "col", "corner", "gen", "ext"]
COL = {"ink": (0, 0, 0), "rot": (255, 0, 0), "col": (0, 160, 0), "corner": (0, 200, 255), "gen": (255, 0, 255), "ext": (0, 0, 255)}

# 作者の一言で「結合すべき」と言われた R2 の区画の組(番号は聞き取りで見せた重ね画の番号)
CASES = [
    ("q22_077", "data/frames/q22_hearing/img/q22_077_layer.png", [(1, 3)], "１と３は結合されるべき"),
    ("q22_133", "data/frames/q22_hearing/img/q22_133_layer.png", [], "下段は３と一体"),
    ("q20_15", "data/frames/q21_hearing/img/q20_15_layer.png", [(1, 3)], "3と1は結合されるべき　4を含めた左下エリアは一つのコマ"),
    ("q20_05", "data/frames/q21_hearing/img/q20_05_layer.png", [(3, 4)], "４の独立を独立とみなさないためにどうするべきか"),
    ("q22_066", "data/frames/q22_hearing/img/q22_066_layer.png", [(3, 4)], "３と４，その間の空白がひとつづき　ただし今のコマ構成は実害ない"),
]


def traced(img, sw):
    ink = img < 128
    masks = {k: np.zeros(ink.shape, np.uint8) for k in KIND.values()}
    real = cv2.line

    def line(dst, p0, p1, color, th, *a, **k):
        ln = inspect.currentframe().f_back.f_lineno
        if ln in KIND: real(masks[KIND[ln]], p0, p1, 1, th)
        return real(dst, p0, p1, color, th, *a, **k)
    M.cv2.line = line
    try:
        old = R.RECT_IN; R.RECT_IN = M.RECT_IN2
        try: a = R.rotate_rects(ink, sw)
        finally: R.RECT_IN = old
        line_img = M.join_ends2(a, sw)
    finally:
        M.cv2.line = real
    rot_only = a & ~ink
    pred = M.regions(line_img, sw, evid=line_img & ~rot_only)
    src = np.full(ink.shape, -1, np.int8)  # 画素ごとの出所(先に描かれたものを優先: 墨 > 回転 > 結び)
    for k in ["ext", "gen", "corner", "col"]: src[masks[k] > 0] = SRC.index(k)
    src[rot_only] = SRC.index("rot"); src[ink] = SRC.index("ink")
    return pred, line_img, src, ink


def boundary(pred, line_img, src, a, b, rad=12):
    """区画 a・b(1始まり)を隔てる線の画素: 両方の区画から rad px 以内の線の画素"""
    k = np.ones((2 * rad + 1,) * 2, np.uint8)
    da = cv2.dilate(pred[a - 1].astype(np.uint8), k) > 0; db = cv2.dilate(pred[b - 1].astype(np.uint8), k) > 0
    m = line_img & da & db
    c = {s: int((src[m] == i).sum()) for i, s in enumerate(SRC)}; c["none"] = int((src[m] == -1).sum())
    return m, c


def picture(gray, pred, src):
    out = S_overlay(gray, pred)
    for i, s in enumerate(SRC[1:], 1):
        out[src == i] = COL[s]
    return out


def S_overlay(gray, pred):
    import q15_switch as S
    return S.overlay(gray, pred)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); rep = []
    for q, path, pairs, said in CASES:
        g = cv2.imread(path, 0); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img)
        pred, line_img, src, ink = traced(img, sw)
        cv2.imwrite(OUT + f"{q}_src.png", picture(g, pred, src))
        row = {"q": q, "said": said, "n": len(pred), "sw": int(sw), "pairs": []}
        for a, b in pairs:
            m, c = boundary(pred, line_img, src, a, b); tot = max(1, sum(c.values()))
            row["pairs"].append({"pair": [a, b], "px": tot, **{k: round(v / tot, 3) for k, v in c.items()}})
        rep.append(row); print(json.dumps(row, ensure_ascii=False))
    json.dump(rep, open(OUT + "report.json", "w"), ensure_ascii=False, indent=1)
