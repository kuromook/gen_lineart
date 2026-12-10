"""Q41 層×コマの表(登録 Q41、30行)。届いた頁と層の画を PC のコマのマスクで同じ bbox に切る(IC1)。層の画はコマの外を白に。
id 中立 q41_r01..、並びは乱数(種 20261212)、群は arm_log.json にだけ。"""
import csv, json, os, random, numpy as np, cv2, collections
OUT = "data/frames/q41_hearing/"; PC = "../lineart-panel-cut/"
os.makedirs(OUT + "img", exist_ok=True)
rows = list(csv.DictReader(open("data/q41/q41_draw30_v2_20261210.csv")))
random.Random(20261212).shuffle(rows)
items = []
for i, r in enumerate(rows, 1):
    rid = f"q41_r{i:02d}"; r["id"] = rid
    L = cv2.imread(r["layer_img"]); Pg = cv2.imread(r["layer_img"].replace("_layer.png", "_page.png"))
    assert L.shape == Pg.shape, rid
    M0 = cv2.imread(PC + r["mask_file"], cv2.IMREAD_GRAYSCALE); bx0, by0, bx1, by1 = json.loads(r["bbox"])
    sub = (M0[by0:by1 + 1, bx0:bx1 + 1] >= 128).astype(np.uint8); n, lab_, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); full = np.zeros(M0.shape, np.uint8); full[by0:by1 + 1, bx0:bx1 + 1] = (lab_ == j) * 255
    M = cv2.resize(full, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA) >= 128  # 追補1: 行のコマ = bbox の中の最大の連結成分
    ys, xs = np.nonzero(M); pad = 8
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, L.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, L.shape[1])
    lc = L.copy(); lc[~M] = 255
    a, b = Pg[y0:y1, x0:x1], lc[y0:y1, x0:x1]
    if a.shape != b.shape: raise SystemExit(f"IC1 大きさが違う {rid}")
    ink = int((cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) < 245).sum())
    assert abs(ink - int(r["ink_in"])) <= 2, (rid, ink, r["ink_in"])
    cv2.imwrite(OUT + f"img/{rid}_page.png", a); cv2.imwrite(OUT + f"img/{rid}_layer.png", b)
    r["crop"] = [int(x0), int(y0), int(x1), int(y1)]
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": "頁の絵の、このコマ(トーンは平らな灰色で塗っていることがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層の、このコマの中だけ(コマの外は白にした)", "target": True}]})
spec = {"interview_id": "q41_effect_layers_per_panel_20261210", "page_title": "コマの中の層 Q41",
        "question": "印の付いた層の、このコマの中に描かれているものは何ですか?(2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層 × コマ(コマ1つに1行)",
        "decides": "コマごとに切ると、層の中身が1つの種類に揃うかが分かる",
        "choices": [{"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で消した部分"},
                    {"value": "unused_memo", "label": "使っていない層・メモ", "help": "原稿に使っていない層、メモ書き"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
sz = [cv2.imread(OUT + f"img/{r['id']}_layer.png").shape[:2] for r in rows]
print("rows", len(rows), "IC1 30/30 同じ大きさ", "群", dict(collections.Counter(r["group"] for r in rows)),
      "切り抜きの短辺 最小", min(min(s) for s in sz), "中央", sorted(min(s) for s in sz)[15], "最大", max(max(s) for s in sz))
