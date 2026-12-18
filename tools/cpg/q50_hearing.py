"""Q50 便の画面(計画 doc/q50_cpg_page_ruling_ui_plan_20261218.md、追補1・2)。部品の選択肢は7つまで → 便2から 背面処理トーン は機械の札に在る便だけ(ユーザー 12-18「背面処理トーンを外す」)。1問 = 1層、同じ頁の層を続けて(頁の順は便の順、頁の中は index の順)。
初期値 = 機械の札(items[].prefill)。部品は LS の tools/ui(prefill のある版。この木の写しは古い)。
点検: 描いた画素 = n_px_canvas、頁と層の画の大きさ、表示の印が census と同じ。非表示・白一色は注(頁をまたいで動かさない —— 頁ごとに続けるため)。
使い方: q50_hearing.py <便>。出力 data/frames/q50_b<NN>/"""
import csv, json, os, shutil, sys, collections
from PIL import Image
B = int(sys.argv[1]); tag = f"b{B:02d}"
D = f"data/census/q50_{tag}_images_20261218/"; OUT = f"data/frames/q50_{tag}/"
chk = {r["q"]: r for r in csv.DictReader(open(D + f"q50_{tag}_images_check_20261218.csv", encoding="utf-8"))}
pagechk = {r["cpg_path"]: r for r in chk.values() if r["kind"] == "page"}
L = list(csv.DictReader(open(f"data/cpg/q50_{tag}_layers_20261218.csv", encoding="utf-8")))
V = {"絵": "picture", "黒消し": "kuro_keshi", "描き文字・動きの線": "kakimoji_motion", "効果線": "effect", "背面処理トーン": "back_tone", "フキダシ": "balloon", "彩色・陰影": "color_shade", "その他": "other"}
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []; arm = []; ic1 = 0; pno = {}; NP = len({x["cpg_path"] for x in L})
for x in L:
    q = f"q50{tag}_{int(x['row']):02d}"; l = chk[q]; p = pagechk[x["cpg_path"]]
    assert l["cpg_path"] == x["cpg_path"] and l["index"] == x["index"] and l["status"] == p["status"] == "描いた", q
    ic1 += int(l["n_px_alpha_gt0"]) == int(x["n_px_canvas"])
    assert str(int(l["hidden_self_or_ancestor"] or 0)) == x["hidden_self_or_ancestor"], q
    pg, ly = D + p["file"], D + l["grey_file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    if x["cpg_path"] not in pno:
        pno[x["cpg_path"]] = len(pno) + 1; shutil.copy(pg, OUT + f"img/p{pno[x['cpg_path']]:02d}_page.png")
    n = pno[x["cpg_path"]]; nl = sum(1 for y in L if y["cpg_path"] == x["cpg_path"]); k = sum(1 for y in L[:int(x["row"])] if y["cpg_path"] == x["cpg_path"])
    rid = f"q50{tag}_r{int(x['row']):02d}"; shutil.copy(ly, OUT + f"img/{rid}_layer.png")
    hid = x["hidden_self_or_ancestor"] == "1"; white = int(l["n_white"] or 0) == int(x["n_px_canvas"])
    notes = ["この層は非表示(頁の絵に写っていない)"] * hid + ["この層は白だけで描かれている"] * white
    ctx = ("・文字(写植)の層は描いていない" if ".ctx" in (p["not_composited"] or "") else "") + ("・描けない種類の層(.cbt)が1つ在り頁の絵に入っていない" if ".cbt" in (p["not_composited"] or "") else "")
    items.append({"id": rid, "prefill": V[x["machine_label"]],
                  "images": [{"id": "page", "src": f"img/p{n:02d}_page.png", "caption": f"頁 {n}/{NP} の絵 —— この頁の層 {k}/{nl}(トーンは平らな灰色{ctx}。原稿の見た目と違うことがある)"},
                             {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(灰の地に層だけ)" + ("。" + "。".join(notes) if notes else ""), "target": True}]})
    arm.append(dict(id=rid, page_no=n, **x))
print(f"IC1 描いた画素 = n_px_canvas {ic1}/{len(L)}")
if ic1 != len(L): sys.exit("点検 不合格 → 表を作らない")
spec = {"interview_id": f"q50_cpg_page_ruling_{tag}_20261218", "page_title": f"層の札 ComicStudio 便{B}",
        "question": "印の付いた層の種類は? 機械が先に選んでいます。合っていればそのまま Enter、違えば選び直してください(1層に2種類以上が混ざるときは「どれでもない」と一言)",
        "unit": "層(同じ頁の層が続きます)",
        "decides": "選んだ札がそのまま、この層の正解として登録される",
        "choices": [{"value": "picture", "label": "絵", "help": "人物・背景など、絵として描いたもの(下絵・線画・ベタ・トーンも)"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正の黒い帯・線"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "effect", "label": "効果線", "help": "集中線・流線・ウニフラなど"},
                    ] + ([{"value": "back_tone", "label": "背面処理トーン", "help": "背景を埋める模様のトーン(おどろ・マーブルなど)"}] if B < 2 or any(x["machine_label"] == "背面処理トーン" for x in L) else []) + ([
                    {"value": "balloon", "label": "フキダシ", "help": "手で描いたフキダシ"},
                    {"value": "color_shade", "label": "彩色・陰影", "help": "色や陰影を塗った層"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}] if B >= 2 else [
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}]),
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(arm, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(items), "頁", len(pno), "初期値", dict(collections.Counter(i["prefill"] for i in items)), "非表示", sum(a["hidden_self_or_ancestor"] == "1" for a in arm))
