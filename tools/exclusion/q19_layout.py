"""Q19(登録 doc/q19_panel_layout_horizontal_first_premise_registration_20261123.md)。本当のコマの多角形で、横が先の分割の前提を数える。
使い方: q19_layout.py ic | run"""
import sys, os, csv, json
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q

PHI = np.radians(np.arange(-89, 91, 1))


def kind(phi_deg):
    a = abs(phi_deg)
    return "横" if a <= 20 else ("縦" if a >= 70 else "斜め")


def best_cut(polys, idx):
    """idx のコマの集まりを1本の直線で分ける。横 → 縦 → 斜めの順、同じ種ではノドの一番広いもの。(種, 角度, 幅, 群A, 群B) か None"""
    best = {}
    for phi, deg in zip(PHI, np.degrees(PHI)):
        n = np.array([-np.sin(phi), np.cos(phi)])
        iv = sorted((float((polys[i] @ n).min()), float((polys[i] @ n).max()), i) for i in idx)
        run_max = -np.inf
        for k in range(len(iv) - 1):
            run_max = max(run_max, iv[k][1])
            gap = iv[k + 1][0] - run_max
            if gap >= 0:
                kd = kind(round(deg))
                if kd not in best or gap > best[kd][2]:
                    best[kd] = (kd, round(deg), gap, [t[2] for t in iv[:k + 1]], [t[2] for t in iv[k + 1:]])
    for kd in ("横", "縦", "斜め"):
        if kd in best: return best[kd]
    return None


def decompose(polys, idx, cuts, depth=0):
    if len(idx) <= 1: return True
    c = best_cut(polys, idx)
    if c is None: return False
    cuts.append((c[0], c[1], c[2], depth))
    return decompose(polys, c[3], cuts, depth + 1) and decompose(polys, c[4], cuts, depth + 1)


def tiers(polys, idx):
    """横だけで分けられるところまで分けた群の数"""
    c = best_cut(polys, idx)
    if c is None or c[0] != "横" or len(idx) <= 1: return 1
    return tiers(polys, c[3]) + tiers(polys, c[4])


def page_type(polys):
    if len(polys) == 1: return "1", [], 1
    cuts = []; ok = decompose(polys, list(range(len(polys))), cuts)
    if not ok: return "N", cuts, tiers(polys, list(range(len(polys))))
    return ("H" if cuts[0][0] == "横" else "V"), cuts, tiers(polys, list(range(len(polys))))


def rect(x0, y0, x1, y1): return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def ic():
    P = [rect(60, 60, 1388, 600), rect(60, 640, 717, 1200), rect(732, 640, 1388, 1200),
         rect(60, 1240, 486, 1988), rect(501, 1240, 947, 1988), rect(962, 1240, 1388, 1988)]
    t, cuts, k = page_type(P)
    hw = [c[2] for c in cuts if c[0] == "横"]; vw = [c[2] for c in cuts if c[0] == "縦"]
    print(f"IC1: 型 {t} / 段 {k} / 横 {hw} / 縦 {vw} → {'合' if t == 'H' and k == 3 and {round(x, 1) for x in hw} == {40.0} and {round(x, 1) for x in vw} == {15.0} else '外れ'}")
    W = [rect(60, 60, 900, 600), rect(920, 60, 1388, 1200), rect(548, 1220, 1388, 1988), rect(60, 620, 528, 1988), rect(548, 620, 900, 1200)]
    t, _, _ = page_type(W); print(f"IC2 風車: 型 {t} → {'合' if t == 'N' else '外れ'}")
    t, _, _ = page_type([rect(60, 60, 700, 1988), rect(740, 60, 1388, 1988)]); print(f"IC3 縦2コマ: 型 {t} → {'合' if t == 'V' else '外れ'}")


def overlaps(polys):
    import cv2
    ms = []
    for p in polys:
        m = np.zeros((2100, 2100), np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32) + 20], 1); ms.append(m)
    return any((ms[i] & ms[j]).sum() > 50 for i in range(len(ms)) for j in range(i + 1, len(ms)))


def run():
    rows = [r for r in csv.DictReader(open(Q.PAGES)) if r["status"] == "描いた"]
    out = []
    for r in rows:
        _, _, polys = Q.load_page(r)
        w, h = int(r["out_w"]), int(r["out_h"])
        t, cuts, k = page_type(polys)
        bleed = any((p[:, 0] < 0).any() or (p[:, 1] < 0).any() or (p[:, 0] > w).any() or (p[:, 1] > h).any() for p in polys)
        hw = [c[2] for c in cuts if c[0] == "横"]; vw = [c[2] for c in cuts if c[0] == "縦"]; sw_ = [c[2] for c in cuts if c[0] == "斜め"]
        out.append({"q": r["q"], "year": r["year_label"], "work": r["work_dir"].split("\\")[-1], "n": len(polys), "type": t, "tiers": k,
                    "h_gaps": hw, "v_gaps": vw, "s_gaps": sw_, "bleed": bleed, "overlap": overlaps(polys) if t == "N" else None})
    json.dump(out, open("data/frames/q19_layout_rows.json", "w"), ensure_ascii=False)
    n = len(out); C = Counter(o["type"] for o in out)
    print(f"頁 {n}: " + " / ".join(f"{t} {C[t]} ({C[t] / n:.0%})" for t in ("H", "V", "N", "1")))
    both = [o for o in out if o["h_gaps"] and o["v_gaps"]]
    wider = sum(np.median(o["h_gaps"]) > np.median(o["v_gaps"]) for o in both)
    print(f"横と縦の両方の分割を持つ頁 {len(both)}: 横のノド > 縦のノド {wider} ({wider / max(len(both), 1):.0%})")
    allh = [g for o in out for g in o["h_gaps"]]; allv = [g for o in out for g in o["v_gaps"]]; alls = [g for o in out for g in o["s_gaps"]]
    q = lambda v: f"中央値 {np.median(v):.1f} (25% {np.percentile(v, 25):.1f} / 75% {np.percentile(v, 75):.1f}) 本 {len(v)}" if v else "なし"
    print("ノドの幅(px、長辺 2048 の縮尺): 横 " + q(allh) + " | 縦 " + q(allv) + " | 斜め " + q(alls))
    print("段の数(型 H の頁):", dict(sorted(Counter(o["tiers"] for o in out if o["type"] == "H").items())))
    N = [o for o in out if o["type"] == "N"]
    print(f"N {len(N)}: 断ち切りあり {sum(o['bleed'] for o in N)} / 重なりあり {sum(bool(o['overlap']) for o in N)} / 重なりなし {sum(not o['overlap'] for o in N)}")
    print("\n## 札ごと")
    for y in sorted({o["year"] for o in out}):
        oo = [o for o in out if o["year"] == y]; c = Counter(o["type"] for o in oo)
        bb = [o for o in oo if o["h_gaps"] and o["v_gaps"]]; ww = sum(np.median(o["h_gaps"]) > np.median(o["v_gaps"]) for o in bb)
        print(f"  {y}: 頁 {len(oo)} / H {c['H']} V {c['V']} N {c['N']} 1 {c['1']} / 横>縦 {ww}/{len(bb)}")
    print("\n## 作品ごと")
    for wk in sorted({o["work"] for o in out}):
        oo = [o for o in out if o["work"] == wk]; c = Counter(o["type"] for o in oo)
        print(f"  {wk}: 頁 {len(oo)} / H {c['H']} V {c['V']} N {c['N']} 1 {c['1']}")


if __name__ == "__main__":
    ic() if sys.argv[1] == "ic" else run()
