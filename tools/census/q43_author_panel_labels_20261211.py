#!/usr/bin/env python
"""**名前 effect の層 × コマの作者の札に Q43 の30行を足し、Q41 と合わせた表 v2 を作る**
(Track Q の頼み `note_q_census_q43_author_panel_labels_20261211.md`)。

単位は **層 × コマ**(鍵 = page_path・layer_id・panel_layer_id・comp_idx)。Q41 の表(v1 にあたる)は書き換えない。
- 点検: sha256 / 鍵の重複(Q43 の中・Q41 との間)/ コマが `panels_v2` に在り panel_bbox が同じ / 層とコマが同じ頁 /
  層が Q43 の画の発注の30層に在る / 鍵が Q43 の統計量の納品 v1 の行に在る / 層が層の札の表(名前 effect v3・Q35・Q36〜Q39)に無い /
  恒久除外の頁でない
- 印字: 札の数、同じ頁の他のコマの bbox を丸ごと含むコマに当たった行(入れ子の疑い)、Q43 の統計量の状態(計れた・コマの中の墨 0)ごとの札
- 出力(非公開): `data/census_full/q31/q_effect_author_panel_labels_v2_20261211.csv`(Q41 30行 + Q43 30行。Q41 の
  `layer_author_label` 列は残し、Q43 の行は空)。**但し書き**: Q の引き方に寄せた行。割合として引用しない

    ./venv/bin/python tools/census/q43_author_panel_labels_20261211.py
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
F = os.path.join(ROOT, "data", "census_full")
D = os.path.join(F, "q31")
IN = os.path.join(D, "q43_author_panel_labels_20261211.csv")
SHA = "22998917d480f93c"
Q41 = os.path.join(D, "q41_author_panel_labels_20261210.csv")
ORDER = os.path.join(ROOT, "outbox", "q43_draw30_images_order_20261211.csv")
STATS = os.path.join(D, "q43_panel_stats_v1_20261211.csv")
LAYER_LABELS = [os.path.join(D, "q_effect_author_labels_v3_20261210.csv"),
                os.path.join(F, "q35", "q35_author_labels_20261207.csv"),
                os.path.join(F, "kk", "kk_author_labels_q36_q38_20261209.csv"),
                os.path.join(F, "kk", "q39_author_labels_20261210.csv")]
PDB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")
OUT = os.path.join(D, "q_effect_author_panel_labels_v2_20261211.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def contains(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]


def main() -> int:
    print("[名前 effect の層 × コマの作者の札 Q43(Track Q の頼み 12-11)]")
    s = hashlib.sha256(open(IN, "rb").read()).hexdigest()
    print(f"    sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    q, q41 = rd(IN), rd(Q41)
    key = lambda r: (r["page_path"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["comp_idx"]))
    bad = collections.Counter()
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    bad["Q41 と鍵が重なる"] += len({key(r) for r in q} & {key(r) for r in q41})
    bad["item_id が Q41 と重なる"] += len({r["item_id"] for r in q} & {r["item_id"] for r in q41})
    c = duckdb.connect(PDB, read_only=True)
    pan = {(p, l, k): list(b) for p, l, k, b in c.execute("select page_path, layer_id, comp_idx, bbox from panels_v2").fetchall()}
    byp = collections.defaultdict(list)
    for (p, l, k), b in pan.items():
        byp[p].append(((l, k), b))
    olay = {(r["page_path"], int(r["layer_id"])) for r in rd(ORDER) if r["kind"] == "layer"}
    st = {key(r): r["status"] for r in rd(STATS)}
    lab = {(r["page_path"], int(r["layer_id"])) for f in LAYER_LABELS for r in rd(f)}
    excl = exclusions.load()
    nest = []
    for r in q:
        pk = (r["page_path"], int(r["panel_layer_id"]), int(r["comp_idx"]))
        lk = (r["page_path"], int(r["layer_id"]))
        if pk not in pan:
            bad["panels_v2 に無いコマ"] += 1; continue
        if json.loads(r["panel_bbox"]) != pan[pk]:
            bad["panel_bbox が panels_v2 と違う"] += 1
        if lk not in olay:
            bad["層が Q43 の画の発注に無い"] += 1
        if key(r) not in st:
            bad["鍵が Q43 の統計量の納品に無い"] += 1
        if lk in lab:
            bad["層に層の札が在る"] += 1
        if r["page_path"] in excl:
            bad["恒久除外の頁"] += 1
        inner = [k for k, b in byp[r["page_path"]] if k != pk[1:] and contains(pan[pk], b)]
        if inner:
            nest.append((r["item_id"], pk[1:], inner, r["author_label"], r["comment"]))
    print(f"    {len(q)} 行 / 頁 {len({r['page_path'] for r in q})} / 層 {len({(r['page_path'], r['layer_id']) for r in q})}"
          f"(画の発注の層 {len(olay)})。札: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in q).most_common()))
    print("    統計量の状態 × 札: " + " / ".join(f"{a}・{b} {n}" for (a, b), n in collections.Counter((st.get(key(r), "無い"), r["author_label"]) for r in q).most_common()))
    print(f"    同じ頁の他のコマの bbox を丸ごと含むコマに当たった行 {len(nest)}(入れ子の疑い。表は直さない): {nest}")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    cols = list(q41[0])
    out = q41 + [{**{k: "" for k in cols}, **r} for r in q]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行 = Q41 {len(q41)} + Q43 {len(q)}、非公開)。0 違い。Q41 の表は書き換えていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
