"""Q37 作者の表(X、追補3)。見た目と列が違う層・同じ画の組の片方は問いの前に外す(追補4)。id 中立 q37_r01..、並びは乱数(種 20261209)、群は arm_log.json にだけ。
頁と層の画の大きさが違えば止まる(IC1)。"""
import csv, json, os, random, shutil, sys, re
from PIL import Image
SRC = {"q37_": "data/census/q37_draw30_images_20261208/", "q37x_": "data/census/q37x_draw24_images_20261208/"}
OUT = "data/frames/q37_hearing/"
chk = {}
for pre, d in SRC.items():
    tag = d.rstrip("/").split("/")[-1]
    for r in csv.DictReader(open(d + tag.replace("images", "images_check") + ".csv")): chk.setdefault(r["q"], {})[r["kind"]] = (d + tag + "/", r)
DROP = {"q37_26": "白一色(グラデーションの層、列は保存された画素)", "q37_27": "白一色(同)", "q37_29": "白一色(同)",
        "q37x_18": "白一色(同)", "q37x_19": "白一色(同)", "q37x_25": "白一色(同)", "q37x_28": "白一色(同)",
        "q37_30": "保存された切れ端から描いたグラデーション", "q37x_24": "同", "q37x_30": "同",
        "q37x_27": "q37x_21 と頁の画も層の画も同じ sha(版の同定は作者に聞くまで決めない。番号の若い方を残す)"}
rows = []
for r in csv.DictReader(open("data/q35/q37_draw_x30_20261208.csv")):
    q = r["q"]
    if q in DROP: print("外した", q, r["layer_name"], DROP[q]); continue
    (dp, pg), (dl, ly) = chk[q]["page"], chk[q]["layer"]
    assert ly["layer_id"] == r["layer_id"] and ly["page_path"] == r["page_path"]
    P, L = dp + pg["file"], dl + ly["file"]
    if Image.open(P).size != Image.open(L).size: sys.exit(f"大きさが違う {q}")
    note = pg["note"]
    tone = bool(re.search(r"トーン", note)); grad = bool(re.search(r"グラデーション", note))
    rows.append(dict(src=q, page=P, layer=L, tone=tone, grad=grad, hidden=ly["hidden_self_or_ancestor"], group="X", **{k: r[k] for k in ("page_path", "layer_id", "layer_name", "year")}))
random.Random(20261209).shuffle(rows)
os.makedirs(OUT + "img", exist_ok=True); items = []
for i, r in enumerate(rows, 1):
    rid = f"q37_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = (["トーンは平らな灰色で塗っている"] if r["tone"] else []) + (["グラデーションは塗っていない"] if r["grad"] else [])
    pc = "頁の絵" + (f"({'・'.join(notes)}。原稿の見た目と違うことがある)" if notes else "")
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": pc},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(白地に層だけ)", "target": True}]})
spec = {"interview_id": "q37_kuro_keshi_outside_7names_20261209", "page_title": "層の中身 Q37",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "黒消しの名前が付いていない層に、黒消しがどれだけあるかが分かる",
        "choices": [{"value": "kuro_keshi", "label": "黒消し", "help": "修正のために黒で隠すもの"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "effect", "label": "効果線", "help": "流線・集中線"},
                    {"value": "unused_memo", "label": "使っていない層・メモ", "help": "原稿に使っていない層、メモ書き"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "非表示", sum(r["hidden"] == "1" for r in rows))
