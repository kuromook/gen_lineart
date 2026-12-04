# -*- coding: utf-8 -*-
"""R3 段2 の見た後の俯瞰: 下絵の判定が作者と腕(B0・B1・B2)のどれかで食い違った層を頁ごとに並べる。

判定には使わない(登録の段2 の記録の「見た後」)。答えのボタンは無く、見るだけ。
層は「作者が下絵と言った」か「どれかの腕が下絵と言った」もので、どれかの腕が作者と食い違うもの。
出力: data/census/r3_stage2_20261201/review_sketch_mismatch/(index.html と縮小画・原寸画への symlink。追跡しない)
使い方: ./venv/bin/python tools/r3/build_sketch_mismatch_review.py
       ./venv/bin/python -m http.server 8766 --bind 0.0.0.0 --directory data/census/r3_stage2_20261201/review_sketch_mismatch
"""
import csv, html, io, json, os

D = "data/census"
V = D + "/r3_stage2_20261201"
OUT = V + "/review_sketch_mismatch"
Q = [V + "/questions_r3_s2b1.json", V + "/questions_r3_s2b2.json"]
ANS = [V + "/r3_s2b1_answers.jsonl", V + "/r3_s2b2_answers.jsonl"]
AJ = {"sketch": "下絵", "line": "線画", "__none__": "どちらでもない", "__unknown__": "分からない"}


def link(src):
    name = os.path.basename(src)
    dst = os.path.join(OUT, "img", name)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(os.path.join(D, src)), dst)
    return "img/" + name


def main():
    os.makedirs(OUT + "/img", exist_ok=True)
    L = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(V + "/r3_stage2_layers_20261201.csv", encoding="utf-8"))}
    pred = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(V + "/r3_stage2_arms_frozen_20261201.csv", encoding="utf-8"))}
    key = {r["page_id"]: r["stratum"] for r in csv.DictReader(io.open(V + "/r3_stage2_pages_key_20261201.csv", encoding="utf-8"))}
    work = {r["page_id"]: r["work_id"] for r in csv.DictReader(io.open(V + "/r3_stage2_pages_20261201.csv", encoding="utf-8"))}
    last = {}
    for p in ANS:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                last[r["item_id"]] = r["value"]
    qs = {}
    for p in Q:
        for pg in json.load(open(p, encoding="utf-8"))["pages"]:
            qs[pg["id"]] = pg
    body, n_all = [], 0
    kinds = {"B2 が多く言った": 0, "B0 が取りこぼした": 0, "B0 が多く言った": 0}
    for pid in sorted(qs):
        pg = qs[pid]
        cards = []
        for ly in pg["layers"]:
            lid = ly["id"].split(":L")[1]
            a = AJ[last[ly["id"]]]
            pr = pred[(pid, lid)]
            said = {arm: pr[arm] == "下絵" for arm in ("B0", "B1", "B2")}
            au = a == "下絵"
            if not (au or any(said.values())):
                continue
            if a == "分からない":
                wrong = []
            else:
                wrong = [arm for arm in ("B0", "B1", "B2") if said[arm] != au]
            if not wrong and a != "分からない":
                continue
            if said["B2"] and not au and a != "分からない":
                kinds["B2 が多く言った"] += 1
            if au and not said["B0"]:
                kinds["B0 が取りこぼした"] += 1
            if said["B0"] and not au and a != "分からない":
                kinds["B0 が多く言った"] += 1
            n_all += 1
            x = L[(pid, lid)]
            hidden = not (x["self_shown"] == "1" and x["ancestors_shown"] == "1")
            arms = " ".join('<span class="arm %s">%s %s</span>' % ("ok" if arm not in wrong else "ng", arm, "下絵" if said[arm] else "—") for arm in ("B0", "B1", "B2"))
            cards.append('''<div class="card%s"><div class="hd">層 %d <b class="au%s">作者: %s</b>%s</div>
<div class="pics"><a href="%s" target="_blank"><img src="%s"></a><a href="%s" target="_blank"><img src="%s"></a></div>
<div class="arms">%s</div><div class="nm">%s<br><span class="path">%s</span></div></div>''' % (
                " uk" if a == "分からない" else "", ly["n"], " s" if au else "", a, ' <span class="hid">非表示</span>' if hidden else "",
                link(ly["layer"]), link(ly["thumb"]), link(ly["frame"]), link(ly["frame_thumb"]), arms,
                html.escape(x["layer_name"] or "(名前なし)"), html.escape(x["ancestor_folders"] or "/")))
        if not cards:
            continue
        body.append('''<section><div class="page"><a href="%s" target="_blank"><img src="%s"></a>
<div class="pt">%s<br>層 %s・%s<br>候補 %d</div></div><div class="grid">%s</div></section>''' % (
            link(pg["page"]), link(pg["page_fit"]), pid, key[pid], html.escape(work[pid].split("_")[1]), len(pg["layers"]), "".join(cards)))
    doc = '''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R3 下絵の食い違い</title><style>
body{font-family:sans-serif;margin:16px;background:#f5f5f3;color:#222}
h1{font-size:18px;margin:0 0 4px}.lead{font-size:13px;color:#555;margin:0 0 12px}
section{display:flex;gap:12px;background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;margin-bottom:12px}
.page img{width:220px;border:1px solid #ccc}.pt{font-size:13px;margin-top:4px}
.grid{display:flex;flex-wrap:wrap;gap:8px;align-content:flex-start}
.card{width:290px;border:1px solid #ccc;border-radius:5px;padding:6px;font-size:12px;background:#fafafa}
.card.uk{opacity:.7;border-style:dashed}.hd{margin-bottom:4px}.au{color:#555}.au.s{color:#b00}
.hid{background:#eee;border:1px solid #999;border-radius:3px;padding:0 3px;margin-left:4px}
.pics{display:flex;gap:4px}.pics img{width:140px;height:140px;object-fit:contain;background:#fff;border:1px solid #ddd}
.arms{margin:4px 0}.arm{display:inline-block;padding:1px 5px;border-radius:3px;margin-right:3px}
.arm.ok{background:#e6f2e6}.arm.ng{background:#f8dcdc;font-weight:bold}
.nm{word-break:break-all}.path{color:#777}
</style></head><body><h1>R3 段2 下絵の食い違い(見た後・判定に使わない)</h1>
<p class="lead">作者か腕のどれかが下絵と言い、どれかの腕が作者と違う層 %d 層(作者「分からない」の層は点線)。
赤い腕 = 作者と違う。左 = 層だけ、右 = 頁の中の位置。押すと原寸。%s</p>%s</body></html>''' % (
        n_all, " / ".join("%s %d" % kv for kv in kinds.items()), "".join(body))
    io.open(OUT + "/index.html", "w", encoding="utf-8").write(doc)
    print("ok", OUT, n_all, "層", kinds)


if __name__ == "__main__":
    main()
