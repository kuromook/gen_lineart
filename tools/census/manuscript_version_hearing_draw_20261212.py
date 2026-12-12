#!/usr/bin/env python
"""**どれが原稿データか —— 作者の聞き取りの30組を引く**(ユーザー 12-12「きく」。画素が合わないのは出力用途による
(Web・見本の縮小、入稿の層の統合、成人向けの修正)、原則は原稿データを使う)。

母集団: 同じ頁の名前の推測 v1 の規則 A(年代フォルダーの下の路が同じ・年代が違う)の組のうち、署名が割れる組(すべて違う・一部割れる)。
組の中でバイト同一の頁は写しの組の早い方1頁に畳む。畳んだ後の頁 2〜4 の組だけ(画面に収める)。恒久除外の頁を含む組は落とす。
落としたものは理由別に印字(規律9)。

頁ごとの目印(機械の推し。作者の答えと照らすまで使わない、規律13):
- 画布(px、構造 DB の `v_canvas_px_w × h`)が組の最大より小さい → 縮小の出力の候補
- 描いた層の数(画素の表で描いた・画素 > 0)が組の最大より少ない → 層の統合の候補
- 路の語(web・sample・merge・入稿・修正・bk・backup・jpg・out)
層(先に固定): S1 画布が違う組 / S2 画布は同じで描いた層の数が違う組 / S3 どちらも同じ組。各 10組、種 20261212。まず1作品1組(作品 = 年代の下の最初の段)、足りなければ同じ層の同じ作品から足す。
層の間では足さない(足りない数を印字)。

出力(非公開): `data/census_full/content_same/manuscript_version_hearing_20261212.csv`(1行1頁: item・stratum・show(a〜d)・page_path・
year_label・canvas_px・n_layers・n_drawn_layers・marks)と、頁の合成画の発注の一覧 `outbox/manuscript_version_hearing_images_order_20261212.csv`

    ./venv/bin/python tools/census/manuscript_version_hearing_draw_20261212.py
"""
import collections
import csv
import os
import random
import re
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
NAMES = os.path.join(F, "content_same", "same_page_names_guess_v1_20261212.csv")
COPIES = os.path.join(F, "page_file_copies_20261123.csv")
PX = os.path.join(F, "full_clip_pixels_layers_merged.csv")
OUT = os.path.join(F, "content_same", "manuscript_version_hearing_20261212.csv")
ORDER = os.path.join(ROOT, "outbox", "manuscript_version_hearing_images_order_20261212.csv")
WORDS = re.compile(r"web|sample|merge|入稿|修正|_bk|backup|jpg|out", re.I)
SEED, PER = 20261212, 10


def main() -> int:
    print("[どれが原稿データか —— 聞き取りの30組を引く(ユーザー 12-12)]")
    nm = [r for r in csv.DictReader(open(NAMES, encoding="utf-8")) if r["name_group_a"]
          and r["name_group_a_sig_side"] in ("署名がすべて違う", "署名が一部割れる")]
    cp = {r["page_path"]: r for r in csv.DictReader(open(COPIES, encoding="utf-8"))}
    excl = exclusions.load()
    con = duckdb.connect(db.PATH, read_only=True)
    canvas = {p: (w or 0) * (h or 0) for p, w, h in con.execute("select page_path, v_canvas_px_w, v_canvas_px_h from pages").fetchall()}
    need = {r["page_path"] for r in nm}
    nl, nd = collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        if r["page_path"] in need:
            nl[r["page_path"]] += 1
            if r["render_status"] == "描いた" and int(r["n_px_a_gt0"] or 0) > 0:
                nd[r["page_path"]] += 1
    g = collections.defaultdict(list)
    for r in nm:
        g[r["name_group_a"]].append(r)
    print(f"    母集団: 規則 A の署名が割れる組 {len(g):,} / 頁 {len(nm):,}")
    drop, cand = collections.Counter(), []
    for k, v in g.items():
        if any(r["page_path"] in excl for r in v):
            drop["恒久除外の頁を含む"] += 1; continue
        # バイト同一を写しの組の早い方に畳む
        by_sha = collections.defaultdict(list)
        sha = {}
        for r in v:
            c = cp.get(r["page_path"], {})
            sha[r["page_path"]] = c.get("copy_group") or r["page_path"]
            by_sha[sha[r["page_path"]]].append(r)
        pages = []
        for s, rr in by_sha.items():
            e = [r for r in rr if cp.get(r["page_path"], {}).get("earliest_in_group") == "1"]
            pages.append((e or sorted(rr, key=lambda r: r["page_path"]))[0])
        if not 2 <= len(pages) <= 4:
            drop[f"畳んだ頁が {'1' if len(pages) < 2 else '5 以上'}"] += 1; continue
        cv = [canvas.get(r["page_path"], 0) for r in pages]
        dl = [nd[r["page_path"]] for r in pages]
        st = "S1 画布が違う" if len(set(cv)) > 1 else ("S2 描いた層の数が違う" if len(set(dl)) > 1 else "S3 どちらも同じ")
        work = r["page_path"].lower().split("\\")[3] if len(r["page_path"].split("\\")) > 4 else ""
        cand.append((k, st, work, sorted(pages, key=lambda r: r["page_path"]), max(cv), max(dl)))
    print("    落とした組: " + " / ".join(f"{a} {b:,}" for a, b in drop.most_common()))
    sc = collections.Counter(c[1] for c in cand)
    print("    候補の組: " + " / ".join(f"{a} {b:,}" for a, b in sorted(sc.items())))
    rnd = random.Random(SEED)
    pick = []
    for st in sorted(sc):
        pool = [c for c in cand if c[1] == st]
        rnd.shuffle(pool)
        seen, got = set(), []
        for c in pool:  # 1巡目: 1作品1組
            if c[2] in seen:
                continue
            seen.add(c[2]); got.append(c)
            if len(got) == PER:
                break
        for c in pool:  # 2巡目: 足りなければ同じ作品から(引いた順のまま)
            if len(got) == PER:
                break
            if c not in got:
                got.append(c)
        print(f"    {st}: 引いた {len(got)}(足りない {PER - len(got)})")
        pick += got
    out, order = [], []
    for i, (k, st, work, pages, mcv, mdl) in enumerate(pick, 1):
        it = f"mv_{i:02d}"
        for j, r in enumerate(pages):
            p = r["page_path"]
            marks = []
            if canvas.get(p, 0) < mcv:
                marks.append("画布が小さい")
            if nd[p] < mdl:
                marks.append("描いた層が少ない")
            w = WORDS.findall(p.split("\\", 2)[-1])
            if w:
                marks.append("路の語 " + ",".join(sorted({x.lower() for x in w})))
            out.append(dict(item=it, stratum=st, name_group_a=k, show="abcd"[j], page_path=p, year_label=r["year_label"],
                            canvas_px=canvas.get(p, 0), n_layers=nl[p], n_drawn_layers=nd[p], marks="; ".join(marks)))
            order.append(dict(q=f"{it}_{'abcd'[j]}", kind="page", page_path=p))
    print(f"    {len(pick)} 組 / 頁 {len(out)}。目印の付いた頁 {sum(1 for o in out if o['marks'])}")
    for f, rows in ((OUT, out), (ORDER, order)):
        with open(f, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"    → {OUT}(非公開)/ {ORDER}({len(order)} 頁の合成画)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
