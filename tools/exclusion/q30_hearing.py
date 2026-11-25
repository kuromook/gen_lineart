"""Q30 作者の20行の表。行の id は中立(q30_r01..)、並びは乱数(種 20261125)、群は arm_log.json にだけ。
頁と層の画の大きさが違えば止まる(IC2)。頁の合成で描けなかった層があれば説明に書く。"""
import csv, json, os, random, shutil, sys, re
from PIL import Image
D = "data/census/q30_draw20_images_20261125/"; OUT = "data/frames/q30_hearing/"
chk = list(csv.DictReader(open("data/census/q30_draw20_images_check_20261125.csv")))
draw = {f"q30_{int(r['row']):02d}": r for r in csv.DictReader(open("data/q30_draw20_20261125.csv"))}
by = {}
for r in chk: by.setdefault(r["q"], {})[r["kind"]] = r
rows = []
for q, d in sorted(draw.items()):
    pg, ly = D + by[q]["page"]["file"], D + by[q]["layer"]["file"]
    assert by[q]["layer"]["layer_id"] == d["layer_id"] and by[q]["layer"]["page_path"] == d["page_path"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    m = re.search(r"描画できなかった (\d+)", by[q]["page"]["note"]); miss = int(m.group(1)) if m else 0
    rows.append({"src": q, "page": pg, "layer": ly, "missing_in_page": miss, **{k: d[k] for k in ("group", "page_path", "layer_id", "layer_name", "year_label")}})
random.Random(20261125).shuffle(rows)
os.makedirs(OUT + "img", exist_ok=True); items = []
for i, r in enumerate(rows, 1):
    rid = f"q30_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    pc = "頁の絵" + (f"(合成で描けなかった層が {r['missing_in_page']} つあり、原稿の見た目と違うことがある)" if r["missing_in_page"] else "")
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": pc},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(白地に層だけ)", "target": True}]})
spec = {"interview_id": "q30_kakimoji_20261125", "page_title": "描き文字の層 Q30",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "名前 effect で効果線と推測されない層を、描き文字とみなしてよいかが決まる",
        "choices": [{"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "kakimoji", "label": "描き文字", "help": "手で描いた文字・擬音"},
                    {"value": "kakitashi", "label": "書き足し", "help": "線画・背景への書き足し"},
                    {"value": "lineart", "label": "線画", "help": "絵の線"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "missing-in-page", [(r["id"], r["missing_in_page"]) for r in rows if r["missing_in_page"]])
