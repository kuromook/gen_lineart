#!/usr/bin/env python
"""**名前 effect の層 × コマの作者の札に Q44 の29行を足し、表 v3(v2 + Q44)を作る**
(Track Q の頼み `note_q_census_q44_author_panel_labels_20261212.md`。Q43 の器具から。30問のうち同じ頁の見込みの1問は Q が外した)。

単位は **層 × コマ**(鍵 = page_path・layer_id・panel_layer_id・comp_idx)。v2 の表は書き換えない。
- 点検: sha256 / 鍵の重複(Q44 の中・v2 との間)/ コマが `panels_v2` に在り panel_bbox が同じ / 層とコマが同じ頁 /
  層が Q44 の画の発注の30層に在る / 鍵が Q43 の統計量の納品 v1 の行に在る / 層が層の札の表(名前 effect v3・Q35・Q36〜Q39)に無い /
  恒久除外の頁でない
- 印字: 札の数、同じ頁の他のコマの bbox を丸ごと含むコマに当たった行(入れ子の疑い)、Q43 の統計量の状態(計れた・コマの中の墨 0)ごとの札
- 出力(非公開): `data/census_full/q31/q_effect_author_panel_labels_v3_20261212.csv`(v2 60行 + Q44 29行。Q44 の行の
  `layer_author_label` は空)。**但し書き**: Q の引き方に寄せた行。割合として引用しない

    ./venv/bin/python tools/census/q44_author_panel_labels_20261212.py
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
IN = os.path.join(D, "q44_author_panel_labels_20261212.csv")
SHA = "bc630fbc741f7956"
Q41 = os.path.join(D, "q_effect_author_panel_labels_v2_20261211.csv")  # v2(Q41 + Q43)
ORDER = os.path.join(ROOT, "outbox", "q44_draw30_images_order_20261212.csv")
STATS = os.path.join(D, "q43_panel_stats_v1_20261211.csv")
LAYER_LABELS = [os.path.join(D, "q_effect_author_labels_v3_20261210.csv"),
                os.path.join(F, "q35", "q35_author_labels_20261207.csv"),
                os.path.join(F, "kk", "kk_author_labels_q36_q38_20261209.csv"),
                os.path.join(F, "kk", "q39_author_labels_20261210.csv")]
PDB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")
OUT = os.path.join(D, "q_effect_author_panel_labels_v3_20261212.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def contains(a, b):
    return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]


def main() -> int:
    print("[名前 effect の層 × コマの作者の札 Q44(Track Q の頼み 12-12)]")
    s = hashlib.sha256(open(IN, "rb").read()).hexdigest()
    print(f"    sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    q, q41 = rd(IN), rd(Q41)
    key = lambda r: (r["page_path"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["comp_idx"]))
    bad = collections.Counter()
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    bad["v2 と鍵が重なる"] += len({key(r) for r in q} & {key(r) for r in q41})
    bad["item_id が v2 と重なる"] += len({r["item_id"] for r in q} & {r["item_id"] for r in q41})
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
            bad["層が Q44 の画の発注に無い"] += 1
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
          f"(画の発注の層 {len(olay)}、札の無い発注の層 {len(olay - {(r['page_path'], int(r['layer_id'])) for r in q})})。札: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in q).most_common()))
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
    print(f"    → {OUT}({len(out)} 行 = v2 {len(q41)} + Q44 {len(q)}、非公開)。0 違い。v2 の表は書き換えていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
