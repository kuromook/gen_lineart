# -*- coding: utf-8 -*-
"""R3d の見た後の俯瞰(判定に使わない。登録の採点 b33000d の後): ユーザー 12-05「やって」で2枚
  over.html : 規則 R が線画と言い、作者が線画と言わなかった層(言いすぎ 30)
  miss.html : 作者が線画と言い、R が線画と言わなかった層(取りこぼし 23)
R3c の器具 build_r3c_miss_review.py を写して R3d の表に替えた。答えのボタンは無く、見るだけ。印(S1・S2)と頁の中の比も出す。
出力: data/census/r3d_20261205/review_miss/(html と縮小画・原寸画への symlink。追跡しない)
使い方: ./venv/bin/python tools/r3/build_r3d_miss_review.py
       ./venv/bin/python -m http.server 8766 --bind 0.0.0.0 --directory data/census/r3d_20261205/review_miss
"""
import csv, html, io, json, os

D = "data/census"
V = D + "/r3d_20261205"
OUT = V + "/review_miss"
Q = [V + "/questions_r3d_b1.json", V + "/questions_r3d_b2.json"]
ANS = [V + "/r3d_b1_answers.jsonl", V + "/r3d_b2_answers.jsonl"]
AJ = {"sketch": "下絵", "other_sketch": "別の頁・版の下絵", "line": "線画", "__none__": "どちらでもない", "__unknown__": "分からない"}
ARMS = ("R", "B0")
PANELS = {"all": "全部のコマ", "some": "一部のコマだけ", "none": "下絵の層が無い"}


def link(src):
    name = os.path.basename(src)
    dst = os.path.join(OUT, "img", name)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(os.path.join(D, src)), dst)
    return "img/" + name


def main():
    os.makedirs(OUT + "/img", exist_ok=True)
    L = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(V + "/r3d_layers_20261205.csv", encoding="utf-8"))}
    pred = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(V + "/r3d_rule_frozen_20261205.csv", encoding="utf-8"))}
    fl = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(V + "/r3d_flags_frozen_20261205.csv", encoding="utf-8"))}
    key = {r["page_id"]: r["stratum"] for r in csv.DictReader(io.open(V + "/r3d_pages_key_20261205.csv", encoding="utf-8"))}
    work = {r["page_id"]: r["work_id"] for r in csv.DictReader(io.open(V + "/r3d_pages_20261205.csv", encoding="utf-8"))}
    last = {}
    for p in ANS:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                last[r["item_id"]] = r
    qs = {}
    for p in Q:
        for pg in json.load(open(p, encoding="utf-8"))["pages"]:
            qs[pg["id"]] = pg

    def build(fname, title, lead, keep):
        body, n_all, n_pages = [], 0, 0
        for pid in sorted(qs):
            pg = qs[pid]
            au_page = {ly["id"].split(":L")[1]: AJ[last[ly["id"]]["value"]] for ly in pg["layers"]}
            cards = []
            for ly in pg["layers"]:
                lid = ly["id"].split(":L")[1]
                a = au_page[lid]
                pr = pred[(pid, lid)]
                if not keep(a, pr["R"]):
                    continue
                f = fl[(pid, lid)]
                n_all += 1
                x = L[(pid, lid)]
                hidden = not (x["self_shown"] == "1" and x["ancestors_shown"] == "1")
                arms = " ".join('<span class="arm">%s %s</span>' % (k, pr[k]) for k in ARMS)
                cards.append('''<div class="card"><div class="hd">層 %d(L%s)%s</div>
<div class="pics"><a href="%s" target="_blank"><img src="%s"></a><a href="%s" target="_blank"><img src="%s"></a></div>
<div class="arms">%s <span class="arm">作者 %s</span> <span class="p">印 %s・比 α %s 色 %s 太さ %s</span></div><div class="nm">%s<br><span class="path">%s</span><br>
<span class="meta">%s・描いた画素 %s・name_rule %s</span></div></div>''' % (
                    ly["n"], lid, ' <span class="hid">非表示</span>' if hidden else "",
                    link(ly["layer"]), link(ly["thumb"]), link(ly["frame"]), link(ly["frame_thumb"]),
                    arms, a, ",".join(k for k in ("S1", "S2") if f[k] == "1") or "なし",
                    f["r_alpha"] or "—", f["r_colour"] or "—", f["r_width"] or "—",
                    html.escape(x["layer_name"] or "(名前なし)"), html.escape(x["ancestor_folders"] or "/"),
                    x["v_layer_kind"], "{:,}".format(int(x["n_px_a_gt0"])), html.escape(x["name_rule"] or "—")))
            if not cards:
                continue
            n_pages += 1
            nS = sum(v == "下絵" for v in au_page.values())
            nL = sum(v == "線画" for v in au_page.values())
            c = last.get(pid + ":page", {}).get("comment", "").strip()
            body.append('''<section><div class="page"><a href="%s" target="_blank"><img src="%s"></a>
<div class="pt"><b>%s</b>%s<br>層 %s・%s<br>候補 %d・作者 下絵 %d・線画 %d<br>下絵のコマ: %s%s</div></div><div class="grid">%s</div></section>''' % (
                link(pg["page"]), link(pg["page_fit"]), pid,
                "",
                key[pid], html.escape(work[pid].split("_")[1]), len(pg["layers"]), nS, nL,
                PANELS.get(last[pid + ":panels"]["value"], "?"),
                "<br>一言: " + html.escape(c) if c else "", "".join(cards)))
        doc = '''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%s</title><style>
body{font-family:sans-serif;margin:16px;background:#f5f5f3;color:#222}
h1{font-size:18px;margin:0 0 4px}.lead{font-size:13px;color:#555;margin:0 0 12px}.lead a{margin-right:12px}
section{display:flex;gap:12px;background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px;margin-bottom:12px}
.page img{width:220px;border:1px solid #ccc}.pt{font-size:13px;margin-top:4px;width:220px}
.tw{background:#fde8c8;border:1px solid #c80;border-radius:3px;padding:0 3px;font-size:11px}
.grid{display:flex;flex-wrap:wrap;gap:8px;align-content:flex-start}
.card{width:290px;border:1px solid #ccc;border-radius:5px;padding:6px;font-size:12px;background:#fafafa}
.hd{margin-bottom:4px}.hid{background:#eee;border:1px solid #999;border-radius:3px;padding:0 3px;margin-left:4px}
.pics{display:flex;gap:4px}.pics img{width:140px;height:140px;object-fit:contain;background:#fff;border:1px solid #ddd}
.arms{margin:4px 0}.arm{display:inline-block;padding:1px 5px;border-radius:3px;margin-right:3px;background:#eee}.p{color:#777}
.nm{word-break:break-all}.path,.meta{color:#777}
</style></head><body><h1>%s</h1><p class="lead"><a href="over.html">線画の言いすぎ</a><a href="miss.html">線画の取りこぼし</a><br>%s 計 %d 層・%d 頁。
左 = 層だけ(白に重ねた)、右 = 頁の中の位置(赤枠)。押すと原寸。見た後の俯瞰で、判定には使わない。</p>%s</body></html>''' % (
            title, title, lead, n_all, n_pages, "".join(body))
        io.open(OUT + "/" + fname, "w", encoding="utf-8").write(doc)
        print("ok", fname, n_all, "層", n_pages, "頁")

    build("over.html", "R3d 線画の言いすぎ", "規則 R が線画と言い、作者が線画と言わなかった層。", lambda a, r: r == "線画" and a not in ("線画", "分からない"))
    build("miss.html", "R3d 線画の取りこぼし", "作者が線画と言い、規則 R が線画と言わなかった層。", lambda a, r: a == "線画" and r != "線画")
    io.open(OUT + "/index.html", "w", encoding="utf-8").write(
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=over.html">')


if __name__ == "__main__":
    main()
