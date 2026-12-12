"""Q44 層×コマの表(登録 Q44、30行から同じ頁の見込みの1行を外して29)。Q41 と同じ画面: 頁の絵のそのコマ / 層のそのコマの中だけ(外は白)。
コマ = PC のマスクの panel_bbox の中の最大の連結成分(Q41 追補1)。IC2: 縮めた画の墨(灰 < 245)のうちコマに在る割合 対 統計量の n_ink_in/n_ink_layer、差 ≤ .10 が 9割以上。
id 中立 q44_r01..、並びは乱数(種 20261215)、群は arm_log.json にだけ。印字 data/q44/q44_hearing_print_20261212.txt"""
import csv, json, os, random, glob, numpy as np, cv2, collections
OUT = "data/frames/q44_hearing/"; IMG = "data/census/q44_draw30_images_20261212/q44_draw30_images_20261212/"
os.makedirs(OUT + "img", exist_ok=True)
masks = {os.path.basename(p): p for p in glob.glob("../lineart-panel-cut/data/census/**/*.png", recursive=True)}
rows = list(csv.DictReader(open("data/q44/q44_draw30_20261212.csv")))
DROP = {"q44_15": "q44_03 と同じ頁の見込み(census 12-12: 層の画の sha 同じ・統計量同じ。名前の推測で作者の札ではない。年代札が同じなので引いた順の前を残す)"}
for q, why in DROP.items(): print("外した", q, [r["group"] for r in rows if r["q"] == q], why)
rows = [r for r in rows if r["q"] not in DROP]
random.Random(20261215).shuffle(rows)
items, d = [], []
for i, r in enumerate(rows, 1):
    rid = f"q44_r{i:02d}"; r["id"] = rid
    L = cv2.imread(IMG + f"{r['q']}_L{r['layer_id']}.png"); Pg = cv2.imread(IMG + f"{r['q']}_page.png")
    assert L.shape == Pg.shape, rid
    M0 = cv2.imread(masks[r["mask_png"]], cv2.IMREAD_GRAYSCALE); bx0, by0, bx1, by1 = json.loads(r["panel_bbox"])
    sub = (M0[by0:by1 + 1, bx0:bx1 + 1] >= 128).astype(np.uint8); n, lab_, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); full = np.zeros(M0.shape, np.uint8); full[by0:by1 + 1, bx0:bx1 + 1] = (lab_ == j) * 255
    M = cv2.resize(full, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA) >= 128
    ys, xs = np.nonzero(M); pad = 8
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, L.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, L.shape[1])
    ink = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY) < 245
    f_img = (ink & M).sum() / max(ink.sum(), 1); f_st = int(r["n_ink_in"]) / int(r["n_ink_layer"])
    r["ink_frac_img"] = round(float(f_img), 4); r["ink_frac_stats"] = round(f_st, 4); d.append(abs(f_img - f_st))
    lc = L.copy(); lc[~M] = 255
    a, b = Pg[y0:y1, x0:x1], lc[y0:y1, x0:x1]
    cv2.imwrite(OUT + f"img/{rid}_page.png", a); cv2.imwrite(OUT + f"img/{rid}_layer.png", b)
    r["crop"] = [int(x0), int(y0), int(x1), int(y1)]
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": "頁の絵の、このコマ(トーンは平らな灰色で塗っていることがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層の、このコマの中だけ(コマの外は白にした)", "target": True}]})
ok = sum(x <= .10 for x in d)
spec = {"interview_id": "q44_effect_orient_coherence_20261212", "page_title": "コマの中の層 Q44",
        "question": "印の付いた層の、このコマの中に描かれているものは何ですか?(2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層 × コマ(コマ1つに1行)",
        "decides": "コマの中の墨の形で効果線を当てられるかが分かる",
        "choices": [{"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で消した部分"},
                    {"value": "unused_memo", "label": "使っていない層・メモ", "help": "原稿に使っていない層、メモ書き"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
sz = [cv2.imread(OUT + f"img/{r['id']}_layer.png").shape[:2] for r in rows]
print("rows", len(rows), "群", dict(collections.Counter(r["group"] for r in rows)))
print(f"IC2: 差 ≤ .10 の行 {ok}/{len(d)} = {ok/len(d):.1%}(9割以上で読む)。最大の差 {max(d):.3f}、中央 {sorted(d)[len(d)//2]:.3f}")
for r in sorted(rows, key=lambda r: -abs(r['ink_frac_img'] - r['ink_frac_stats']))[:5]:
    print(" ", r["id"], r["q"], r["group"], "画", r["ink_frac_img"], "統計", r["ink_frac_stats"])
print("切り抜きの短辺 最小", min(min(s) for s in sz), "中央", sorted(min(s) for s in sz)[len(sz)//2], "最大", max(max(s) for s in sz))
if ok / len(d) < .9: raise SystemExit("IC2 外れ —— 読まない")
