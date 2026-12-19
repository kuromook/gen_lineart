"""Q51 の画面(登録 doc/q51_cpg_kk_rule3_extension_hearing_registration_20261219.md)。初期値なし。ボタンは Q50 便3〜 と同じ7つ。
A/B の形は arm_log にだけ。点検: IC1 描いた画素 = n_px_canvas、頁と層の画の大きさ。非表示(祖先まで、census の照合の列)は注。
使い方: q51_hearing.py <便 1|2>。出力 data/frames/q51_s<N>/"""
import csv, json, os, shutil, sys
from PIL import Image
S = int(sys.argv[1]); tag = f"s{S}"
D = f"data/census/q51_{tag}_images_20261219/"; OUT = f"data/frames/q51_{tag}/"
chk = {r["q"]: r for r in csv.DictReader(open(D + f"q51_{tag}_images_check_20261219.csv", encoding="utf-8"))}
pagechk = {r["cpg_path"]: r for r in chk.values() if r["kind"] == "page"}
L = list(csv.DictReader(open(f"data/cpg/q51_{tag}_layers_20261219.csv", encoding="utf-8")))
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []; arm = []; ic1 = 0; pno = {}; NP = len({x["cpg_path"] for x in L}); nhid = 0
for x in L:
    q = f"q51{tag}_{int(x['row']):02d}"; l = chk[q]; p = pagechk[x["cpg_path"]]
    assert l["cpg_path"] == x["cpg_path"] and l["index"] == x["index"] and l["status"] == p["status"] == "描いた", q
    ic1 += int(l["n_px_alpha_gt0"]) == int(x["n_px_canvas"])
    pg, ly = D + p["file"], D + l["grey_file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    if x["cpg_path"] not in pno:
        pno[x["cpg_path"]] = len(pno) + 1; shutil.copy(pg, OUT + f"img/p{pno[x['cpg_path']]:02d}_page.png")
    n = pno[x["cpg_path"]]; nl = sum(1 for y in L if y["cpg_path"] == x["cpg_path"]); k = sum(1 for y in L[:int(x["row"])] if y["cpg_path"] == x["cpg_path"])
    rid = f"q51{tag}_r{int(x['row']):02d}"; shutil.copy(ly, OUT + f"img/{rid}_layer.png")
    hid = str(l.get("hidden_self_or_ancestor") or "0") == "1"; nhid += hid
    white = int(l["n_white"] or 0) == int(x["n_px_canvas"])
    notes = ["この層は非表示(頁の絵に写っていない)"] * hid + ["この層は白だけで描かれている"] * white
    ctx = "・文字(写植)の層は描いていない" if ".ctx" in (p.get("not_composited") or "") else ""
    items.append({"id": rid,
                  "images": [{"id": "page", "src": f"img/p{n:02d}_page.png", "caption": f"頁 {n}/{NP} の絵 —— この頁で聞く層 {k}/{nl}(トーンは平らな灰色{ctx}。原稿の見た目と違うことがある)"},
                             {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(灰の地に層だけ)" + ("。" + "。".join(notes) if notes else ""), "target": True}]})
    arm.append(dict(id=rid, page_no=n, hidden=int(hid), **x))
print(f"IC1 描いた画素 = n_px_canvas {ic1}/{len(L)}")
if ic1 != len(L): sys.exit("点検 不合格 → 表を作らない")
spec = {"interview_id": f"q51_cpg_layer_kind_{tag}_20261219", "page_title": f"層の種類 ComicStudio Q51-{S}",
        "question": "印の付いた層の種類は?(1層に2種類以上が混ざるときは「どれでもない」と一言)",
        "unit": "層(同じ頁の層が続きます)",
        "decides": "選んだ札がこの層の正解として登録され、層の種類を見分ける規則が決まる",
        "choices": [{"value": "picture", "label": "絵", "help": "人物・背景など、絵として描いたもの(下絵・線画・ベタ・トーンも)"},
                    {"value": "kuro_keshi", "label": "黒消し", "help": "修正の黒い帯・線"},
                    {"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "effect", "label": "効果線", "help": "集中線・流線・ウニフラなど"},
                    {"value": "balloon", "label": "フキダシ", "help": "手で描いたフキダシ"},
                    {"value": "color_shade", "label": "彩色・陰影", "help": "色や陰影を塗った層"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(arm, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(items), "頁", len(pno), "非表示", nhid)
