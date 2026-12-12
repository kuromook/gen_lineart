""".cpg 名前の裁定の目視の便 12層(cpg_namecheck_draw.py)の作者の表。q35_hearing.py から。
行の id は中立(cn_r01..)、並びは乱数(種 20261218)、群(品番 / 背面処理の `背景` / 描き文字の `黒文字`・`白文字`)は arm_log.json にだけ。
頁と層の画の大きさが違えば止まる。頁の合成で描かなかった文字の層・トーンの塗り方は説明に書く。"""
import csv, json, os, random, shutil, sys
from PIL import Image
B = "data/census/cpg_namecheck12_images_20261212/"; D = B + "cpg_namecheck12_images_20261212/"; OUT = "data/frames/cpg_namecheck12_hearing/"
chk = list(csv.DictReader(open(B + "cpg_namecheck12_images_check_20261212.csv", encoding="utf-8")))
draw = {r["q"]: r for r in csv.DictReader(open("data/cpg/cpg_namecheck12_draw_20261212.csv", encoding="utf-8"))}
by = {}
for r in chk: by.setdefault(r["q"], {})[r["kind"]] = r
GD = "data/census/cpg_namecheck12_grey_20261212/cpg_namecheck12_grey_20261212/"
# 文字の4層は白の画素が4〜6割(cs_v3 n_white)→ 灰 128 の地の版(ユーザー 12-12「灰の地の版を頼む」)
GREY = {q: GD + f"{q}_L{draw[q]['index']}_grey.png" for q in ("cn_09", "cn_10", "cn_11", "cn_12")}
for g_ in GREY.values():
    if not os.path.exists(g_): sys.exit(f"灰の版が無い {g_}")
rows = []
for q, d in sorted(draw.items()):
    p, l = by[q]["page"], by[q]["layer"]
    assert l["index"] == d["index"] and l["cpg_path"] == d["cpg_path"] == p["cpg_path"], q
    assert p["status"] == l["status"] == "描いた", q
    pg, ly = D + p["file"], D + l["file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    if q in GREY:
        if Image.open(GREY[q]).size != Image.open(pg).size: sys.exit(f"灰の版の大きさが違う {q}")
        ly = GREY[q]
    ctx = 0
    for part in p["not_composited"].split(";"):
        if ".ctx" in part: ctx = int(part.strip().split()[-1])
    rows.append({"src": q, "page": pg, "layer": ly, "grey": q in GREY, "ctx_not_drawn": ctx, "hidden": l["hidden_self_or_ancestor"],
                 **{k: d[k] for k in ("group", "cpg_path", "index", "name")}})
random.Random(20261218).shuffle(rows)
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []
for i, r in enumerate(rows, 1):
    rid = f"cn_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = ["トーンは網点を描かず平らな灰色で塗っている"] + (["文字(写植)の層は描いていない"] if r["ctx_not_drawn"] else [])
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": f"頁の絵({'・'.join(notes)}。原稿の見た目と違うことがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": ("印の付いた層(灰の地に層だけ。白く描いた部分が見えるように地を灰にしている)" if r["grey"] else "印の付いた層(白地に層だけ)"), "target": True}]})
spec = {"interview_id": "cpg_namecheck12_20261212", "page_title": "層の中身 ComicStudio 12",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "ComicStudio の原稿で、層の名前から「背面処理のトーン」「描き文字」を当ててよいかが決まる",
        "choices": [{"value": "back_tone", "label": "背面処理のトーン", "help": "おどろ・マーブルなど、背景に敷くトーン"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "picture", "label": "絵", "help": "人物・背景など、絵として描いたもの"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "group", {g: sum(r["group"] == g for r in rows) for g in sorted({r["group"] for r in rows})},
      "灰の地", sum(r["grey"] for r in rows), "文字を描かなかった頁", sum(1 for r in rows if r["ctx_not_drawn"]), "非表示", sum(r["hidden"] not in ("0", "") for r in rows))
