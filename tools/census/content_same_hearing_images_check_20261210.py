#!/usr/bin/env python
"""**中身が同じ頁の聞き取りの試しの画(抽出側の納品)を数える** —— 組の中で頁の合成画の sha256 がそろうか。

画は開かない(sha256 は抽出側の対応表の `png_sha256` を使い、census でファイルの sha256 と照らすだけ)。
- 点検: 対応表の鍵と頁 = 発注の一覧(同じ順)/ ファイル = 届いた PNG / `png_sha256` = ファイルの sha256 / 描けなかった 0
- 数: 試しの組(40)ごとに、見せる頁の画の sha256 がそろうか。部(門・同点)× 描いた層の数(1〜4・5 以上)× 描けない層の印で印字する
- **そろった組は、画を見ても見分けが付かない**(縮小した合成画として)。そろわない組は、署名(各層の描いた画素の数・外枠)が同じでも
  画が違う —— 署名に入らない何か(画素の中身・表示・合成の設定など)が違う。どれかは調べていない
- 出力(非公開): `data/census_full/content_same/content_same_hearing_images_by_item_20261210.csv`(1行1組: png_same・n_png)。v1 の表は書き換えない

    ./venv/bin/python tools/census/content_same_hearing_images_check_20261210.py
"""
import collections
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "content_same")
IMG = os.path.join(D, "content_same_hearing_images_20261210")
CHECK = os.path.join(D, "content_same_hearing_images_check_20261210.csv")
ORDER = os.path.join(ROOT, "outbox", "content_same_hearing_images_order_20261210.csv")
HEAR = os.path.join(D, "content_same_hearing_20261210.csv")
OUT = os.path.join(D, "content_same_hearing_images_by_item_20261210.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    print("[中身が同じ頁の聞き取りの試し: 組の中で画の sha256 がそろうか]")
    o, c, h = rd(ORDER), rd(CHECK), rd(HEAR)
    bad = collections.Counter()
    if [(r["q"], r["page_path"]) for r in o] != [(r["q"], r["page_path"]) for r in c]:
        bad["対応表の鍵・頁が発注と違う"] += 1
    if {r["file"] for r in c} != set(os.listdir(IMG)):
        bad["ファイルが対応表と違う"] += 1
    for r in c:
        if hashlib.sha256(open(os.path.join(IMG, r["file"]), "rb").read()).hexdigest() != r["png_sha256"]:
            bad["png_sha256 がファイルと違う"] += 1
        if r["status"] != "描いた":
            bad["描けなかった"] += 1
    ps = {r["q"].rsplit("_page", 1)[0] if r["q"].endswith("_page") else r["q"]: r["png_sha256"] for r in c}
    g = collections.defaultdict(list)
    for r in h:
        k = f"{r['item']}_{r['show']}"
        if k not in ps:
            bad["試しの行に画が無い"] += 1; continue
        g[r["item"]].append((r, ps[k]))
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    out, tab = [], collections.Counter()
    for it in sorted(g):
        v = g[it]
        r0 = v[0][0]
        nd = int(r0["n_drawn_layers"])
        unr = any(int(x[0]["n_unreadable_nonfolder"]) > 0 for x in v)
        n_png = len({s for _, s in v})
        out.append(dict(item=it, part=r0["part"], content_group=r0["content_group"], n_shown=len(v), n_png=n_png,
                        png_same=int(n_png == 1), n_drawn_layers=nd, has_unreadable_nonfolder=int(unr), is_r3c=r0["is_r3c"],
                        year_labels=";".join(x[0]["year_label"] for x in v)))
        tab[(r0["part"], "5以上" if nd >= 5 else str(nd), n_png == 1)] += 1
    print(f"    点検 0 違い(頁 {len(c)}、組 {len(out)})")
    for part in ("門", "同点"):
        s = [r for r in out if r["part"] == part]
        print(f"    {part} {len(s)} 組: 画がそろった {sum(r['png_same'] for r in s)} / そろわない {sum(1 - r['png_same'] for r in s)}")
        for nd in ("1", "2", "3", "4", "5以上"):
            a, b = tab[(part, nd, True)], tab[(part, nd, False)]
            if a + b:
                print(f"        描いた層 {nd}: そろった {a} / そろわない {b}")
    for lab, f in (("描けない層の印あり", 1), ("印なし", 0)):
        s = [r for r in out if r["has_unreadable_nonfolder"] == f]
        print(f"    {lab} {len(s)} 組: そろった {sum(r['png_same'] for r in s)} / そろわない {sum(1 - r['png_same'] for r in s)}")
    r3 = [r for r in out if r["is_r3c"] == "1"]
    print(f"    R3c の組: {[(r['item'], 'そろった' if r['png_same'] else 'そろわない') for r in r3]}")
    print(f"    そろわない組: {[r['item'] for r in out if not r['png_same']]}")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
