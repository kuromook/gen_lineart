"""Q33 1便 作者の20行の表(q32_hearing.py から)。行の id は中立(q33a_r01..)、並びは乱数(種 20261129)、KS などは arm_log.json にだけ。
頁と層の画の大きさが違えば止まる(IC2)。頁の合成で描けなかった層があれば説明に書く。"""
import csv, json, os, random, shutil, sys, re
from PIL import Image
D = "data/census/q33_kc_ruling_images_20261128/"; OUT = "data/frames/q33_hearing_b1/"
chk = list(csv.DictReader(open("data/census/q33_kc_ruling_images_20261128/q33_kc_ruling_images_check_20261128.csv")))
draw = {f"q33_{int(r['row']):02d}": r for r in csv.DictReader(open("data/q31/q33_kc_ruling_20261128.csv")) if r["batch"] == "1"}
by = {}
for r in chk: by.setdefault(r["q"], {})[r["kind"]] = r
rows = []
for q, d in sorted(draw.items()):
    pg, ly = D + by[q]["page"]["file"], D + by[q]["layer"]["file"]
    assert by[q]["layer"]["layer_id"] == d["layer_id"] and by[q]["layer"]["page_path"] == d["page_path"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    m = re.search(r"描画できなかった[^0-9;]*(\d+)", by[q]["page"]["note"]); miss = int(m.group(1)) if m else 0
    t = re.search(r"トーン[^;]*?(\d+)", by[q]["page"]["note"]); tone = int(t.group(1)) if t else 0
    gr = re.search(r"グラデーション[^;]*?(\d+)", by[q]["page"]["note"]); grad = int(gr.group(1)) if gr else 0
    rows.append({"src": q, "page": pg, "layer": ly, "missing_in_page": miss, "tone_flat": tone, "grad_unpainted": grad, **{k: d[k] for k in ("batch", "page_path", "layer_id", "layer_name", "year_label")}})
random.Random(20261129).shuffle(rows)
os.makedirs(OUT + "img", exist_ok=True); items = []
for i, r in enumerate(rows, 1):
    rid = f"q33a_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = (["トーンは平らな灰色で塗っている"] if r["tone_flat"] else []) + (["グラデーションは塗っていない"] if r["grad_unpainted"] else []) + ([f"合成で描けなかった層が {r['missing_in_page']} つある"] if r["missing_in_page"] else [])
    pc = "頁の絵" + (f"({'・'.join(notes)}。原稿の見た目と違うことがある)" if notes else "")
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": pc},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(白地に層だけ)", "target": True}]})
spec = {"interview_id": "q33_kc_ruling_b1_20261128", "page_title": "effect の層 Q33-1",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "名前 effect の層のうち、どれを黒消しとみなしてよいかが決まる(描き文字・効果線・動きの線との分け方も)",
        "choices": [{"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で隠すもの"},
                    {"value": "kakimoji", "label": "描き文字", "help": "手で描いた文字・擬音"},
                    {"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "motion", "label": "動きの線", "help": "動きを表す線"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "tone", sum(1 for r in rows if r["tone_flat"]), "missing-in-page", [(r["id"], r["missing_in_page"]) for r in rows if r["missing_in_page"]])
