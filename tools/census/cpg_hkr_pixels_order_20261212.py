#!/usr/bin/env python
"""**ComicStudio(.cpg)の分離の材料の発注の一覧 —— 最初の1作品 58頁**(基盤の通達 `note_all_cpg_separation_order_20261212.md`
の順番 2、ユーザーの承認 2026-12-12)。

一覧は cs_v3 の層の表と LS の a 札 v4 から作る(画は開かない)。
- 頁: cs_v3 の層の表で cpg_path が作品のフォルダーの下にある頁(58)。恒久除外の頁は落とす(理由ごとに印字)
- 層の画: `.cra`・`.ctn`・`.clf` で、LS の a 札 v4 が 0 の層(a=1 は決定論の除外で画にしない。.cpg の発注は a 札を門にする)。
  文字の層 `.ctx` は画にしない
- 画素の表: 頁の全層(a 札・種別に関わらず)
- 印字: 種別 × a 札の数、落としたもの、層の画の数
- 出力: `outbox/cpg_hkr_pixels_order_20261212.csv`(kind=page / layer。layer は `draw_image` 1/0 で画にするか)

    ./venv/bin/python tools/census/cpg_hkr_pixels_order_20261212.py
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
A4 = os.path.join(C, "cpg_a_verdict_v4_20261201.csv")
KEY = "\\hkr2010ebook\\"
DRAW = (".cra", ".ctn", ".clf")
OUT = os.path.join(ROOT, "outbox", "cpg_hkr_pixels_order_20261212.csv")


def main() -> int:
    print("[.cpg の分離の材料の発注の一覧(最初の1作品)]")
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in csv.DictReader(open(A4, encoding="utf-8-sig"))}
    excl = exclusions.load()
    rows = [r for r in csv.DictReader(open(LAY, encoding="utf-8-sig")) if KEY in r["cpg_path"].lower()]
    drop = collections.Counter()
    keep = []
    for r in rows:
        if r["cpg_path"] in excl:
            drop["恒久除外の頁"] += 1; continue
        if (r["cpg_path"], r["index"]) not in a:
            drop["a 札 v4 に無い層"] += 1; continue
        keep.append(r)
    pages = sorted({r["cpg_path"] for r in keep})
    tab = collections.Counter((r["ext"], a[(r["cpg_path"], r["index"])]) for r in keep)
    print(f"    頁 {len(pages)} / 層 {len(keep)}。落とした: {dict(drop) or 0}")
    print("    種別 × a 札: " + " / ".join(f"{e} a={v} {n}" for (e, v), n in sorted(tab.items())))
    out = [dict(kind="page", cpg_path=p, index="", ext="", name="", draw_image=1) for p in pages]
    for r in sorted(keep, key=lambda r: (r["cpg_path"], int(r["index"]))):
        d = int(r["ext"] in DRAW and a[(r["cpg_path"], r["index"])] == "0")
        out.append(dict(kind="layer", cpg_path=r["cpg_path"], index=r["index"], ext=r["ext"], name=r["name"], draw_image=d))
    n_img = sum(1 for o in out if o["kind"] == "layer" and o["draw_image"])
    print(f"    層の画 {n_img}(" + " / ".join(f"{e} {sum(1 for o in out if o['kind'] == 'layer' and o['draw_image'] and o['ext'] == e)}" for e in DRAW)
          + f")/ 画素の表の層 {len(keep)}")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
