"""Q15(登録 doc/q15_panel_region_switch_on_author_pages_registration_20261123.md)。
使い方: q15_switch.py ic1 | tune | check GAMMA | author GAMMA
合成は Q13/Q14 の器具をそのまま使う。出力 data/frames/q15_*"""
import sys, os, json
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T

F3P = (1.0, 0.5)
GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


def coverage(img, f1g):
    b = Q.arm_B0(img)
    if not b or not f1g: return 0.0
    u = np.zeros(img.shape, bool)
    for m in f1g: u |= m
    return float((u & b[0]).sum() / b[0].sum())


def arms(img, sw):
    f1 = Q.arm_F1(img)
    f1g = Q.grow(f1, sw); f3g = Q.grow(T.arm_F3(img, *F3P, f1), sw)
    return f1g, f3g, coverage(img, f1g)


def syn_job(r):
    fr, _, polys = Q.load_page(r)
    truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        f1g, f3g, cov = arms(img, sw)
        out.append({"q": r["q"], "cut": ck, "cov": cov, "F1": Q.page_value(truth, f1g)[0], "F3": Q.page_value(truth, f3g)[0],
                    "year": r["year_label"]})
    return out


def syn(split):
    with Pool(8) as p:
        return [x for ch in p.imap_unordered(syn_job, Q.rows(split)) for x in ch]


def table(rows, gammas):
    res = []
    for g in gammas:
        meds = []
        for ck in T.CUTS:
            v = [r["F1"] if r["cov"] >= g else r["F3"] for r in rows if r["cut"] == ck]
            meds.append(np.median(v))
        res.append((np.mean(meds), -g, g, meds))
    for ck in T.CUTS:
        print(f"  {ck}: F1 {np.median([r['F1'] for r in rows if r['cut'] == ck]):.3f} / F3 {np.median([r['F3'] for r in rows if r['cut'] == ck]):.3f}"
              f"  (頁 {sum(r['cut'] == ck for r in rows)})")
    print("| γ | 平均 | " + " | ".join(T.CUTS) + " |")
    for m, _, g, meds in sorted(res, reverse=True):
        print(f"| {g} | {m:.4f} | " + " | ".join(f"{x:.3f}" for x in meds) + " |")
    return sorted(res, reverse=True)[0][2]


def ic1():
    h, w = 2048, 1448; img = np.full((h, w), 255, np.uint8)
    rects = [(60, 60, 1388, 700), (60, 740, 700, 1400), (740, 740, 1388, 1400), (60, 1440, 700, 1988), (740, 1440, 1388, 1988)]
    polys = []
    for x0, y0, x1, y1 in rects:
        cv2.rectangle(img, (x0, y0), (x1, y1), 0, 3); polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float))
    truth = Q.truth_masks(polys, img.shape)
    f1g, f3g, cov = arms(img, Q.stroke_width(img))
    for g in GRID:
        pred = f1g if cov >= g else f3g
        T_ = np.array([t.ravel() for t in truth]); P = np.array([p.ravel() for p in pred])
        inter = T_.astype(float) @ P.T.astype(float); iou = inter / (T_.sum(1)[:, None] + P.sum(1)[None] - inter)
        rr, cc = Q.linear_sum_assignment(-iou)
        print(f"IC1 γ{g}: 被覆 {cov:.3f} / 推し量り {len(pred)} / 最小 IoU {iou[rr, cc].min():.4f} → {'合' if len(pred) == 5 and iou[rr, cc].min() >= 0.99 else '外れ'}")


def main():
    mode = sys.argv[1]
    if mode == "ic1": return ic1()
    if mode in ("tune", "check"):
        rows = syn(mode)
        json.dump(rows, open(f"data/frames/q15_{mode}_rows.json", "w"))
        if mode == "tune":
            print("選んだ γ:", table(rows, GRID))
        else:
            g = float(sys.argv[2]); table(rows, (g,))
        return
    if mode == "author": return author(float(sys.argv[2]))


COLS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128)]


def overlay(gray, pred):
    base = cv2.cvtColor((128 + gray // 2).astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
    for i, m in enumerate(pred):
        c = np.array(COLS[i % len(COLS)][::-1], np.float32)
        base[m] = base[m] * 0.55 + c * 0.45
    out = base.astype(np.uint8)
    for i, m in enumerate(pred):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, COLS[i % len(COLS)][::-1], 4)
        ys, xs = np.nonzero(m); y, x = int(np.median(ys)), int(np.median(xs))
        cv2.putText(out, str(i + 1), (x - 20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 9)
        cv2.putText(out, str(i + 1), (x - 20, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 3)
    return out


def author(g):
    import random, hashlib
    spec13 = json.load(open("data/frames/q13_cut_hearing/questions.json"))
    IMG = "data/census/q12_trial20_images_20261122/"; OUT = "data/frames/q15_hearing/"
    os.makedirs(OUT + "img", exist_ok=True)
    pages, seen, log = [], {}, []
    for it in spec13["items"]:
        src = it["images"][1]["src"]; h = hashlib.md5(open(IMG + src, "rb").read()).hexdigest()
        if h in seen: print("同じ画素の頁を1つに:", it["id"], "=", seen[h]); continue
        seen[h] = it["id"]; pages.append((it["id"], src))
    items = []
    for q, src in pages:
        gray = cv2.cvtColor(cv2.imread(IMG + src), cv2.COLOR_BGR2GRAY)
        img = np.where(gray < 128, 0, 255).astype(np.uint8)
        f1g, f3g, cov = arms(img, Q.stroke_width(img))
        same = len(f1g) == len(f3g) and all((a == b).all() for a, b in zip(f1g, f3g))
        pick = "F1" if cov >= g else "F3"
        log.append({"q": q, "cov": cov, "S": pick, "n_F1": len(f1g), "n_F3": len(f3g), "same": same})
        cv2.imwrite(OUT + f"img/{q}_layer.png", gray)
        for arm, pred in (("F1", f1g),) + ((("F3", f3g),) if not same else ()):
            rid = f"{q}_{'a' if arm == 'F1' else 'b'}"
            cv2.imwrite(OUT + f"img/{rid}.png", overlay(gray, pred))
            items.append({"id": rid, "images": [
                {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(前に答えた層)"},
                {"id": "pred", "src": f"img/{rid}.png", "caption": f"推し量ったコマ({len(pred)}コマ、番号つき)", "target": True}]})
    random.Random(20261123).shuffle(items)
    spec = {
        "interview_id": "q15_panel_guess_20261123", "page_title": "推し量ったコマ Q15",
        "question": "色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?",
        "unit": "推し量ったコマの組(頁に1組。同じ頁が2回出ることがある —— 別のやり方の推し量り)",
        "decides": "枠からコマを推し量るやり方のうち、作者の頁で使えるものが決まる",
        "choices": [
            {"value": "match", "label": "合っている", "help": "コマの数も形も合う"},
            {"value": "near", "label": "ほぼ合う", "help": "1〜2コマ違う(足りない・余計・つながっている)"},
            {"value": "wrong", "label": "違う", "help": "3コマ以上違う、または形が大きく違う"},
            {"value": "__unknown__", "label": "分からない", "help": "一言あれば自由記入に"},
        ],
        "items": items,
    }
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print("行", len(items), "/ 頁", len(pages))
    for r in log: print(r)


if __name__ == "__main__":
    main()
