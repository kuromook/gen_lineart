"""a の表の『名前』で確定の行が、ComicStudio v3 の層の表に何層あるかを数える(落とさない。曝露を見るだけ)。

- 母集団: 抽出側 `comicstudio_v3_layers_PRIVATE_v2_20261129.csv`(216,622層。`.cru` と名簿の先頭の型紙の塊は入っていない)
- 名前は完全一致(`picture_exclusion_filter.py` と同じ。全角半角・空白を畳まない)
- `.clip` の種別(raster / folder / mask_fill …)と `.cpg` の拡張子は**別の区分**なので、種別は当てずに拡張子ごとに印字する(規律13)
- 表の鍵(名前)だけを印字する。表に無い名前は印字しない(`text` の層名を出さないため。条例9)

使い方: ../lineart/venv/bin/python tools/cpg_v3_confirmed_names_exposure.py [--out data/comicstudio/...tsv]
"""
import argparse
import collections
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from picture_exclusion_filter import load_rules  # noqa: E402

TABLE = "config/picture_exclusion_draft_20261111.tsv"
PAGES = "data/comicstudio/comicstudio_v3_pages_20261128.csv"
LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=LAYERS)
    ap.add_argument("--out", default="data/comicstudio/cpg_v3_confirmed_names_exposure_20261128.tsv")
    a = ap.parse_args()

    on, off = load_rules(TABLE)
    names = sorted({r["key"] for r in on if r["how"] == "名前"})
    print(f"表: 確定 {len(on)}行 / 効かない {len(off)}行。うち『名前』で確定 {sum(r['how'] == '名前' for r in on)}行 = 名前 {len(names)}個")

    ver_of = {}
    with io.open(PAGES, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ver_of[r["cpg_path"]] = "v" + r["format_version"]

    n_all = 0
    n_ver = collections.Counter()
    hit = {k: collections.Counter() for k in names}   # (ext, ver) -> 層
    pages = {k: set() for k in names}
    with io.open(a.layers, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            n_all += 1
            ver = ver_of[r["cpg_path"]]
            n_ver[ver] += 1
            if r["name"] in hit:
                hit[r["name"]][(r["ext"], ver)] += 1
                pages[r["name"]].add(r["cpg_path"])

    print(f"母集団: v3 の層 {n_all:,}(" + " / ".join(f"{v} {n:,}" for v, n in sorted(n_ver.items())) + f")、頁 {len(ver_of):,}")
    rows = []
    for k in names:
        c = hit[k]
        tot = sum(c.values())
        ext = collections.Counter()
        ver = collections.Counter()
        for (e, v), n in c.items():
            ext[e] += n
            ver[v] += n
        rows.append((k, tot, len(pages[k]),
                     ", ".join(f"{e} {n:,}" for e, n in ext.most_common()),
                     " / ".join(f"{v} {ver[v]:,}" for v in sorted(n_ver))))
    rows.sort(key=lambda x: -x[1])
    print(f"{'名前':<28}{'層':>8}{'率(/v3全層)':>13}{'頁':>6}  拡張子 | 版")
    for k, tot, npg, by_ext, by_ver in rows:
        print(f"{k!r:<28}{tot:>8,}{tot / n_all:>13.5f}{npg:>6}  {by_ext or '—'} | {by_ver}")
    hit_rows = sum(x[1] for x in rows)
    print(f"計: 当たる層 {hit_rows:,} / {n_all:,} = {hit_rows / n_all:.5f}(完全一致なので名前どうしは重ならない)")
    print(f"当たらない名前: {sum(1 for x in rows if x[1] == 0)} / {len(names)}")
    with io.open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["name", "layers", "rate_of_v3_layers", "pages", "by_ext", "by_version"])
        for k, tot, npg, by_ext, by_ver in rows:
            w.writerow([k, tot, f"{tot / n_all:.5f}", npg, by_ext, by_ver])
    print(f"書いた: {a.out}")


if __name__ == "__main__":
    main()
