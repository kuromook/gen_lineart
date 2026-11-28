# -*- coding: utf-8 -*-
"""`.cpg`(ComicStudio v3)で a の第1回の名前の聞き取りの20行を、数で選ぶ。

問いは `.clip` の第2回(2026-11-12)と同じ:「この種・この名前の層は、どの頁でも『絵から除外』してよいですか」
答え: よい(どの頁でも除外してよい)/ だめ(絵のことがある)/ 分からない + 一言。

**選び方を先に書く(規律9: 選別は測定である。落としたものを理由別に数えて印字する)**:
  母集団 = v3 の層 216,622(`.cru` と名簿の先頭の型紙の塊は入っていない)。
  行0 = トーンの層(拡張子 `.ctn` 全部)。拡張子は作者の分類ではないので**種ごと聞く**(規律13。答えが規則になる)
  行1 = テキストの層(拡張子 `.ctx` 全部)。**名前は出さない**(条例9。奥付に作者の個人情報)
  行2〜 = (拡張子, 名前) を層の数の多い順。`.clip` で同じ名前が確定し、**種別が対応する**(raster↔`.cra`、
         folder↔`.clf`)行だけ、作者の前の答えを初期値に置く(変えられる)。種別が違う同名は初期値を置かない
         (`.clip` の答えは名前×種別への答え。規律13)。落とす: `.ctn` `.ctx`(行0・行1で覆う)/ 名前に `描き文字` を含む
         (作者 2026-11-12「描き文字はtrack qの担当」)/ 既に上の行にあるもの
  合わせて20行(作者の聞き取り上限。条例7)。作品単位の数は印字するが、並べ替えには使わない。
"""
import collections
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from picture_exclusion_filter import load_rules  # noqa: E402

TABLE = "config/picture_exclusion_draft_20261111.tsv"
LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"
PAGES = "data/comicstudio/comicstudio_v3_pages_20261128.csv"
OUT = "data/comicstudio/cpg_name_hearing_round1_rows_20261128.csv"
N_ROWS = 20
KIND_LABEL = {".ctn": "トーン", ".ctx": "テキスト", ".cra": "ラスター", ".clf": "フォルダー",
              ".cgu": "圧縮", ".cbt": "cbt", ".ctp": "下絵属性の画像", ".csa": "クイックマスク"}


def work_of(cpg_path):
    parts = cpg_path.replace("/", "\\").split("\\")
    # F:\manuscripts\<年>\<作品>\... の <年>\<作品>
    return "\\".join(parts[2:4])


def main():
    on, _ = load_rules(TABLE)
    KIND2EXT = {"raster": ".cra", "folder": ".clf"}
    confirmed = {(KIND2EXT.get(r["kind"]), r["key"]) for r in on if r["how"] == "名前"}
    confirmed_names = {r["key"] for r in on if r["how"] == "名前"}

    ver = {}
    for r in csv.DictReader(io.open(PAGES, encoding="utf-8", newline="")):
        ver[r["cpg_path"]] = r["format_version"]

    n = collections.Counter()
    pages = collections.defaultdict(set)
    works = collections.defaultdict(set)
    vers = collections.defaultdict(collections.Counter)
    tone_names = collections.Counter()
    n_all = 0
    for r in csv.DictReader(io.open(LAYERS, encoding="utf-8", newline="")):
        n_all += 1
        e = r["ext"]
        key = (e, None) if e in (".ctn", ".ctx") else (e, r["name"])
        if e == ".ctn":
            tone_names[r["name"]] += 1
        n[key] += 1
        pages[key].add(r["cpg_path"])
        works[key].add(work_of(r["cpg_path"]))
        vers[key]["v" + ver[r["cpg_path"]]] += 1

    rows = []
    ex = ", ".join(k for k, _ in tone_names.most_common(4))
    rows.append(((".ctn", None), f"(トーンの層 全部 —— 名前の例: {ex})", "", ""))
    rows.append(((".ctx", None), "(テキストの層 全部 —— 名前は出しません)", "", ""))

    dropped = collections.Counter()
    taken = {r[0] for r in rows}
    for key in sorted(n, key=lambda k: -n[k]):
        if len(rows) >= N_ROWS:
            break
        if key in taken:
            continue
        if key[1] is None:
            continue
        if "描き文字" in key[1]:
            dropped["名前に描き文字(Track Q の持ち分)"] += 1
            continue
        if key in confirmed:
            rows.append((key, key[1], "よい(どの頁でも除外してよい)",
                         "`.clip` で同じ名前・対応する種別が確定(作者の答え 2026-11-11/12)"))
        else:
            if key[1] in confirmed_names:
                dropped["(入れたが初期値なし)同名・種別違い"] += 1
            rows.append((key, key[1], "", ""))

    with io.open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "show_name", "kind", "ext", "n_layers", "n_pages", "n_works", "by_version",
                    "prefill", "prefill_from", "answer", "comment"])
        for i, (key, show, pre, src) in enumerate(rows):
            w.writerow([i, show, KIND_LABEL.get(key[0], key[0]), key[0], n[key], len(pages[key]),
                        len(works[key]), " / ".join(f"{v} {c:,}" for v, c in sorted(vers[key].items())),
                        pre, src, "", ""])

    covered = sum(n[r[0]] for r in rows)
    print(f"母集団 v3 の層 {n_all:,} / 頁 {len(ver):,}")
    print(f"行 {len(rows)}(うち初期値あり {sum(1 for r in rows if r[2])})。20行で覆う層 {covered:,} / {n_all:,} = {covered / n_all:.5f}")
    print("選ぶ途中で飛ばした (拡張子,名前): " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "0"))
    for i, (key, show, pre, _) in enumerate(rows):
        print(f"{i:>2} {KIND_LABEL.get(key[0]):<6} {show[:40]:<42} 層 {n[key]:>7,} 頁 {len(pages[key]):>5,} 作品 {len(works[key]):>4}  {'初期値:' + pre if pre else ''}")
    miss = sorted((k, n[k]) for k in n if k[1] in confirmed_names and k not in {r[0] for r in rows})
    print("20行に入らなかった `.clip` 確定名(層): " + (", ".join(f"{k[1]}{k[0]} {c}" for k, c in miss) or "0"))
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
