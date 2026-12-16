"""Q48 作者の表(登録 doc/q48_cpg_effect_like_layers_by_stats_registration_20261215.md、追補1)。q47_hearing.py から(問い・ボタンは登録どおり Q47 と同じ)。
点検: IC1 描いた画素 = n_px_canvas、頁と層の画の大きさ、表示(自身と祖先)。白一色の層は注を付けて後ろへ。
行の id は中立 q48_r01..、並びは種 20261224、層(H・L)は arm_log.json にだけ。出力 data/frames/q48_hearing/"""
import csv, json, os, random, shutil, sys, collections
from PIL import Image
D = "data/census/q48_draw30_images_20261216/"; OUT = "data/frames/q48_hearing/"
chk = collections.defaultdict(dict)
for r in csv.DictReader(open(D + "q48_draw30_images_check_20261216.csv", encoding="utf-8")): chk[r["q"]][r["kind"]] = r
draw = list(csv.DictReader(open("data/cpg/q48_draw30_20261216.csv", encoding="utf-8")))
rows = []; ic1 = ic2 = nb = 0
for d in draw:
    q = f"q48_{int(d['row']):02d}"; p, l = chk[q]["page"], chk[q]["layer"]
    assert l["cpg_path"] == d["cpg_path"] == p["cpg_path"] and l["index"] == d["index"], q
    assert p["status"] == l["status"] == "描いた", q
    ic1 += int(l["n_px_alpha_gt0"]) == int(d["n_px_canvas"])
    if l["hidden_self_or_ancestor"] not in ("0", ""): sys.exit(f"非表示 {q}")
    pg, ly = D + p["file"], D + l["grey_file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    ctx = 0
    for part in p["not_composited"].split(";"):
        if ".ctx" in part: ctx = int(part.strip().split()[-1])
    rows.append({"src": q, "page": pg, "layer": ly, "ctx_not_drawn": ctx, "n_white": int(l["n_white"]), **{k: d[k] for k in ("stratum", "name", "name_group", "cpg_path", "index", "year", "work", "n_px_canvas", "orient_coherence", "fill", "n_comp_ge400")}})
print(f"IC1 描いた画素 = n_px_canvas {ic1}/30")
if ic1 != 30: sys.exit("点検 不合格 → 表を作らない")
random.Random(20261224).shuffle(rows)
for r in rows: r["all_white"] = int(r["n_white"] == int(r["n_px_canvas"]))
rows.sort(key=lambda r: r["all_white"])  # 白一色の層は注を付けて後ろへ(スキル author-hearing 9)
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []
for i, r in enumerate(rows, 1):
    rid = f"q48_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = ["トーンは網点を描かず平らな灰色で塗っている"] + (["文字(写植)の層は描いていない"] if r["ctx_not_drawn"] else [])
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": f"頁の絵({'・'.join(notes)}。原稿の見た目と違うことがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(灰の地に層だけ。白く描いた部分が見えるように地を灰にしている)" + ("。この層は白だけで描かれている" if r["all_white"] else ""), "target": True}]})
spec = {"interview_id": "q48_cpg_effect_like_layers_20261216", "page_title": "層の中身 ComicStudio 30",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "ComicStudio の原稿で、効果線がどの層に描かれているかを探す手がかりが決まる",
        "choices": [{"value": "effect", "label": "効果線", "help": "集中線・流線・ウニフラなど"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "picture", "label": "絵", "help": "人物・背景など、絵として描いたもの"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正の黒い帯・線"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "層", dict(collections.Counter(r["stratum"] for r in rows)), "白の画素 > 0", sum(r["n_white"] > 0 for r in rows), "文字を描かなかった頁", sum(1 for r in rows if r["ctx_not_drawn"]))
print("白一色(注・後ろへ)", [r["id"] for r in rows if r["all_white"]])
print("1問目", rows[0]["id"], rows[0]["src"])
