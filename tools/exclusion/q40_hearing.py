"""Q40 名前 effect・直線 ≥ .97 の層の表(登録 追補2、29層)。id 中立 q40_r01..、並びは乱数(種 20261211)、群は arm_log.json にだけ。
頁と層の画の大きさが違えば止まる(IC1)。q40_18 は中身が同じ頁の組で外す(新しい方 q40_17 を残す)。"""
import csv, json, os, random, shutil, sys, re
from PIL import Image
SRC = {"q40_": "data/census/q40_draw30_images_20261210/"}
OUT = "data/frames/q40_hearing/"
chk = {}
for pre, d in SRC.items():
    tag = d.rstrip("/").split("/")[-1]
    for r in csv.DictReader(open(d + tag.replace("images", "images_check") + ".csv")): chk.setdefault(r["q"], {})[r["kind"]] = (d + tag + "/", r)
NOFRAME = {"q40_10", "q40_26", "q40_28"}  # 納品の本文: 新しい版で保存し直した .clip で枠線の画素が無い
DROP = {"q40_18": "census の中身が同じ頁 v1 で q40_17 と同じ組 cs00500(頁の画・層の画とも sha256 同じ)。12-10 の規則で新しい方(2021 = q40_17)を残す"}
rows = []
for i0, r in enumerate(csv.DictReader(open("data/q40/q40_draw30_20261210.csv")), 1):
    q = f"q40_{i0:02d}"; assert q == r["q"]; pass
    if q in DROP: print("外した", q, r["layer_name"], DROP[q]); continue
    (dp, pg), (dl, ly) = chk[q]["page"], chk[q]["layer"]
    assert ly["layer_id"] == r["layer_id"] and ly["page_path"] == r["page_path"]
    P, L = dp + pg["file"], dl + ly["file"]
    if Image.open(P).size != Image.open(L).size: sys.exit(f"大きさが違う {q}")
    note = pg["note"]
    tone = bool(re.search(r"トーン", note)); grad = bool(re.search(r"グラデーション", note))
    rows.append(dict(src=q, page=P, layer=L, tone=tone, grad=grad, hidden=ly["hidden_self_or_ancestor"], group=r["group"], clip=ly["layer_clip"], opacity=ly["layer_opacity_256"], **{k: r[k] for k in ("page_path", "layer_id", "layer_name", "year_label")}))
random.Random(20261211).shuffle(rows)
os.makedirs(OUT + "img", exist_ok=True); items = []
for i, r in enumerate(rows, 1):
    rid = f"q40_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = (["トーンは平らな灰色で塗っている"] if r["tone"] else []) + (["グラデーションは塗っていない"] if r["grad"] else []) + (["コマ枠の線は出ていない"] if r["src"] in NOFRAME else [])
    pc = "頁の絵" + (f"({'・'.join(notes)}。原稿の見た目と違うことがある)" if notes else "")
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": pc},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(白地に層だけ。クリッピングの層も切り抜かずに層全体を出している)", "target": True}]})
spec = {"interview_id": "q40_effect_lines_band_20261210", "page_title": "層の中身 Q40",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "直線が多い層のうち、どんな層が効果線なのかが分かる",
        "choices": [{"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で消した部分"},
                    {"value": "unused_memo", "label": "使っていない層・メモ", "help": "原稿に使っていない層、メモ書き"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
import collections
print("rows", len(rows), "非表示", sum(r["hidden"] == "1" for r in rows), "群", collections.Counter(r["group"] for r in rows), "クリッピング", sum(r["clip"] == "1" for r in rows), "不透明度<256", sum(r["opacity"] != "256" for r in rows))
