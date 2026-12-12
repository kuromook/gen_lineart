"""Q45 作者の表(cpg_namecheck_hearing.py から)。27行、行の id は中立(q45_r01..)、並びは乱数(種 20261219)、側(KS′)・群は arm_log.json にだけ。
祖先のフォルダーが非表示の層(頁の合成に写らない)は頁の絵の説明に書く。頁と層の画の大きさが違えば止まる。白の画素は 27層とも 0(灰の地の版なし)。"""
import csv, json, os, random, shutil, sys
from PIL import Image
B = "data/census/q45_draw27_images_20261213/"; D = B + "q45_draw27_images_20261213/"; OUT = "data/frames/q45_hearing/"
chk = list(csv.DictReader(open(B + "q45_draw27_images_check_20261213.csv", encoding="utf-8")))
draw = {f"q45_{int(r['row']):02d}": r for r in csv.DictReader(open("data/cpg/q45_draw30_v2b_20261213.csv", encoding="utf-8"))}
by = {}
for r in chk: by.setdefault(r["q"], {})[r["kind"]] = r
assert set(by) == set(draw) and len(draw) == 27
rows = []
for q, d in sorted(draw.items()):
    p, l = by[q]["page"], by[q]["layer"]
    assert l["index"] == d["index"] and l["cpg_path"] == d["cpg_path"] == p["cpg_path"], q
    assert p["status"] == l["status"] == "描いた" and int(l["n_white"] or 0) == 0, q
    pg, ly = D + p["file"], D + l["file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    ctx = sum(int(x.strip().split()[-1]) for x in p["not_composited"].split(";") if ".ctx" in x)
    rows.append({"src": q, "page": pg, "layer": ly, "hidden_anc": l["hidden_self_or_ancestor"] == "1", "ctx_not_drawn": ctx,
                 **{k: d[k] for k in ("side", "group", "cpg_path", "index", "year", "work", "KS", "KR", "rshare")}})
random.Random(20261219).shuffle(rows)
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []
for i, r in enumerate(rows, 1):
    rid = f"q45_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = (["印の付いた層は非表示のフォルダーの中にあり、この頁の絵には写っていない"] if r["hidden_anc"] else []) + \
            ["トーンは網点を描かず平らな灰色で塗っている"] + (["文字(写植)の層は描いていない"] if r["ctx_not_drawn"] else [])
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": f"頁の絵({'・'.join(notes)}。原稿の見た目と違うことがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(白地に層だけ)", "target": True}]})
spec = {"interview_id": "q45_cpg_kuro_keshi_20261213", "page_title": "層の中身 Q45",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "ComicStudio の原稿で、黒消しの候補の層のうち、どれを黒消しとみなしてよいかが決まる",
        "choices": [{"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で隠すもの"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "side", {s: sum(r["side"] == s for r in rows) for s in ("KS1", "KS0")},
      "祖先が非表示", {s: sum(r["hidden_anc"] and r["side"] == s for r in rows) for s in ("KS1", "KS0")}, "文字を描かなかった頁", sum(1 for r in rows if r["ctx_not_drawn"]))
