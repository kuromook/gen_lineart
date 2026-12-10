#!/usr/bin/env python
"""**名前 effect の層 × コマの作者の札(Q41)を、層の札とは別の表として置く**
(Track Q の頼み `note_q_census_q41_author_panel_labels_20261210.md`)。

単位は **層 × コマ**(鍵 = page_path・layer_id・panel_layer_id・comp_idx)。層の札の表(名前 effect v3)は書き換えない。
- 点検: sha256 / 鍵の重複 / コマが census の `panels_v2`(`census_panels.duckdb`、読み取りのみ)に在り panel_bbox が同じ /
  札の層が名前 effect の札の表 v3 に在り、`layer_author_label` が v3 の `author_class_v2`(描き文字と動きの線を1分類にした札、11-28)と同じ / 層とコマが同じ頁 / 恒久除外の頁でない
- 印字: 札の数、層の札と層 × コマの札が違う行の数(違いは単位が違うので食い違いではない)、panels_v2 で同じ頁の他のコマの
  bbox を丸ごと含むコマに当たった行(入れ子。Q の知らせ 1件)

出力(非公開): `data/census_full/q31/q41_author_panel_labels_20261210.csv`(Q の表そのまま)と点検の印字だけ。
**但し書き**: Q の引き方に寄せた30行。割合として引用しない。

    ./venv/bin/python tools/census/q41_author_panel_labels_20261210.py
"""
import collections
import csv
import hashlib
import json
import os
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "q31")
IN = os.path.join(D, "q41_author_panel_labels_20261210.csv")
SHA = "385b3767a9900849"
V3 = os.path.join(D, "q_effect_author_labels_v3_20261210.csv")
PDB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")


def contains(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]


def main() -> int:
    print("[名前 effect の層 × コマの作者の札 Q41(Track Q の頼み 12-10)]")
    s = hashlib.sha256(open(IN, "rb").read()).hexdigest()
    print(f"    {os.path.basename(IN)} sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    q = list(csv.DictReader(open(IN, encoding="utf-8")))
    v3 = {(r["page_path"], int(r["layer_id"])): r for r in csv.DictReader(open(V3, encoding="utf-8"))}
    excl = exclusions.load()
    c = duckdb.connect(PDB, read_only=True)
    pan = {(p, l, k): list(b) for p, l, k, b in c.execute("select page_path, layer_id, comp_idx, bbox from panels_v2").fetchall()}
    byp = collections.defaultdict(list)
    for (p, l, k), b in pan.items():
        byp[p].append(((l, k), b))
    key = lambda r: (r["page_path"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["comp_idx"]))
    bad = collections.Counter()
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    nest = []
    for r in q:
        pk = (r["page_path"], int(r["panel_layer_id"]), int(r["comp_idx"]))
        if pk not in pan:
            bad["panels_v2 に無いコマ"] += 1; continue
        if json.loads(r["panel_bbox"]) != pan[pk]:
            bad["panel_bbox が panels_v2 と違う"] += 1
        lk = (r["page_path"], int(r["layer_id"]))
        if lk not in v3:
            bad["札の層が名前 effect v3 に無い"] += 1
        elif v3[lk]["author_class_v2"] != r["layer_author_label"]:
            bad["layer_author_label が v3 の author_class_v2 と違う"] += 1
        if r["page_path"] in excl:
            bad["恒久除外の頁"] += 1
        inner = [k for k, b in byp[r["page_path"]] if k != pk[1:] and contains(pan[pk], b)]
        if inner:
            nest.append((r["item_id"], pk[1:], inner, r["author_label"], r["comment"]))
    print(f"    {len(q)} 行 / 頁 {len({r['page_path'] for r in q})} / 層 {len({(r['page_path'], r['layer_id']) for r in q})}。札: "
          + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in q).most_common()))
    diff = collections.Counter((r["layer_author_label"], r["author_label"]) for r in q if r["layer_author_label"] != r["author_label"])
    print(f"    層の札と層 × コマの札が違う行 {sum(diff.values())}(単位が違うので食い違いではない): "
          + " / ".join(f"{a}→{b} {n}" for (a, b), n in diff.most_common()))
    print(f"    同じ頁の他のコマの bbox を丸ごと含むコマに当たった行 {len(nest)}(入れ子の疑い。表は直さない): {nest}")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    print("    0 違い。層の札の表は書き換えていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
