"""Q46 作者の表(登録 doc/q46_cpg_kakimoji_layers_content_registration_20261215.md)。cpg_namecheck_hearing.py から。
点検: IC1 描いた画素 = n_px_canvas、IC2 B の行は census の推測の列 v1 が 1、頁と層の画の大きさ、表示(自身と祖先)。
行の id は中立 q46_r01..、並びは種 20261220、層(A・B・C)は arm_log.json にだけ。出力 data/frames/q46_hearing/"""
import csv, json, os, random, shutil, sys, collections
from PIL import Image
D = "data/census/q46_draw30_images_20261215/"; OUT = "data/frames/q46_hearing/"
chk = collections.defaultdict(dict)
for r in csv.DictReader(open(D + "q46_draw30_images_check_20261215.csv", encoding="utf-8")): chk[r["q"]][r["kind"]] = r
draw = list(csv.DictReader(open("data/cpg/q46_draw30_20261215.csv", encoding="utf-8")))
guess = {(r["cpg_path"], r["index"]): r["kakimoji_guess_cpg_folder_moji"] for r in csv.DictReader(open("../lineart-census/data/census_full/cs_v3/cpg_kakimoji_guess_v1_20261212.csv", encoding="utf-8"))}
rows = []; ic1 = ic2 = nb = 0
for d in draw:
    q = f"q46_{int(d['row']):02d}"; p, l = chk[q]["page"], chk[q]["layer"]
    assert l["cpg_path"] == d["cpg_path"] == p["cpg_path"] and l["index"] == d["index"], q
    assert p["status"] == l["status"] == "描いた", q
    ic1 += int(l["n_px_alpha_gt0"]) == int(d["n_px_canvas"])
    if d["stratum"] == "B": nb += 1; ic2 += guess.get((d["cpg_path"], d["index"])) == "1"
    if l["hidden_self_or_ancestor"] not in ("0", ""): sys.exit(f"非表示 {q}")
    pg, ly = D + p["file"], D + l["grey_file"]
    if Image.open(pg).size != Image.open(ly).size: sys.exit(f"大きさが違う {q}")
    ctx = 0
    for part in p["not_composited"].split(";"):
        if ".ctx" in part: ctx = int(part.strip().split()[-1])
    rows.append({"src": q, "page": pg, "layer": ly, "ctx_not_drawn": ctx, "n_white": int(l["n_white"]), **{k: d[k] for k in ("stratum", "name", "cpg_path", "index", "year", "work", "n_px_canvas")}})
print(f"IC1 描いた画素 = n_px_canvas {ic1}/30 / IC2 B の行で推測の列 = 1 {ic2}/{nb}")
if ic1 != 30 or ic2 != nb: sys.exit("点検 不合格 → 表を作らない")
random.Random(20261220).shuffle(rows)
for r in rows: r["all_white"] = int(r["n_white"] == int(r["n_px_canvas"]))
rows.sort(key=lambda r: r["all_white"])  # 白一色の層は注を付けて後ろへ(スキル author-hearing 9)
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(OUT + "img")
items = []
for i, r in enumerate(rows, 1):
    rid = f"q46_r{i:02d}"; r["id"] = rid
    shutil.copy(r["page"], OUT + f"img/{rid}_page.png"); shutil.copy(r["layer"], OUT + f"img/{rid}_layer.png")
    notes = ["トーンは網点を描かず平らな灰色で塗っている"] + (["文字(写植)の層は描いていない"] if r["ctx_not_drawn"] else [])
    items.append({"id": rid, "images": [{"id": "page", "src": f"img/{rid}_page.png", "caption": f"頁の絵({'・'.join(notes)}。原稿の見た目と違うことがある)"},
                                        {"id": "layer", "src": f"img/{rid}_layer.png", "caption": "印の付いた層(灰の地に層だけ。白く描いた部分が見えるように地を灰にしている)" + ("。この層は白だけで描かれている" if r["all_white"] else ""), "target": True}]})
spec = {"interview_id": "q46_cpg_kakimoji_layers_20261215", "page_title": "層の中身 ComicStudio 描き文字 30",
        "question": "印の付いた層には何が描かれていますか?(1層に2種類以上が混ざるときは「どれでもない」を選び、一言で中身を書いてください)",
        "unit": "層(頁に1行)",
        "decides": "ComicStudio の原稿で、層の名前・フォルダーから「描き文字・動きの線」を当ててよいか、効果線がその層に入っているかが決まる",
        "choices": [{"value": "kakimoji_motion", "label": "描き文字・動きの線", "help": "手で描いた文字・擬音、動きを表す線(分けない)"},
                    {"value": "effect", "label": "効果線", "help": "集中線・流線・ウニフラなど"},
                    {"value": "picture", "label": "絵", "help": "人物・背景など、絵として描いたもの"},
                    {"value": "other", "label": "その他", "help": "上のどれでもない種類(一言で)"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("rows", len(rows), "層", dict(collections.Counter(r["stratum"] for r in rows)), "白の画素 > 0", sum(r["n_white"] > 0 for r in rows), "文字を描かなかった頁", sum(1 for r in rows if r["ctx_not_drawn"]))
print("白一色(注・後ろへ)", [r["id"] for r in rows if r["all_white"]])
print("1問目", rows[0]["id"], rows[0]["src"])
