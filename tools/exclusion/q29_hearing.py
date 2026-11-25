"""Q29 作者の20行の表(登録 追補2 の20行、問い・ボタンは Q9 のまま)。行の id は中立(q29_r01..)、並びは乱数(種 20261125)。
どのセルの行かは arm_log.json にだけ書く。頁と層の画の大きさが違えば止まる(IC2)。"""
import csv, json, os, random, shutil, sys
from PIL import Image
D = "data/census/q29_draw20_images_20261125/"; OUT = "data/frames/q29_hearing/"
chk = list(csv.DictReader(open("data/census/q29_draw20_images_check_20261125.csv")))
draw = {f"q29_{int(r['row']):02d}": r for r in csv.DictReader(open("data/q29/draw20_20261125.csv"))}
by = {}
for r in chk: by.setdefault(r["q"], {})[r["kind"]] = r
rows = []
for q, d in sorted(draw.items()):
    pg, ly = D + by[q]["page"]["file"], D + by[q]["layer"]["file"]
    assert by[q]["layer"]["layer_id"] == d["layer_id"]
    s1, s2 = Image.open(pg).size, Image.open(ly).size
    if s1 != s2: sys.exit(f"大きさが違う {q} {s1} {s2}")
    hidden = by[q]["layer"].get("layer_shown_bit0") == "0"
    rows.append({"src": q, "page": pg, "layer": ly, "hidden": hidden, **{k: d[k] for k in ("page_path", "layer_id", "set", "AN", "AF3", "added")}})
random.Random(20261125).shuffle(rows)
os.makedirs(OUT + "img", exist_ok=True); items = []
for i, r in enumerate(rows, 1):
    rid = f"q29_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    cap = "印の付いた層(白地に層だけ)" + (" —— この層は原稿では非表示" if r["hidden"] else "")
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": "頁の絵"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": cap, "target": True}]})
spec = {"interview_id": "q29_effect_lines_20261125", "page_title": "効果線の層 Q29",
        "question": "印の付いた層は、効果線(流線・集中線)の層ですか?",
        "unit": "層(頁に1行)",
        "decides": "線の統計で効果線の層を見分ける当て方が、名前より作者に近いかが決まる",
        "choices": [{"value": "effect", "label": "効果線", "help": "流線・集中線の層"},
                    {"value": "not_effect", "label": "効果線でない", "help": "線画・背景・その他"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "hidden", [r["id"] for r in rows if r["hidden"]])
