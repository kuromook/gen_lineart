#!/usr/bin/env python
"""**Q42 の納品(名前 effect の層 × コマの統計量 500行)を census の表と照らし、印の列を足した写しを作る**
(抽出側の納品 `deliver_q42_panel_stats_20261211.md`)。

- 点検: sha256 / 行の鍵と順 = 発注の一覧 / `n_ink_layer` = census の画素の表の `n_px_a_gt0`(113層とも自身のマスクなしなので完全一致のはず)/
  状態ごとの数(計れた・コマの中の墨 0)
- 印の列(落とさない): `content_same_older`(中身が同じ頁 v1 でバイトの違う組の古い方の頁)/ `layer_author_label`(一覧から)
- 出力(非公開): `data/census_full/q31/q42_panel_stats_v1_20261211.csv`(納品の列 + 印の列)。納品の表はそのまま置く

    ./venv/bin/python tools/census/q42_panel_stats_check_20261211.py
"""
import collections
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "q31", "q42d")
IN = os.path.join(D, "q42_panel_stats_20261211.csv")
SHAF = os.path.join(D, "q42_panel_stats_20261211.sha256")
ORDER = os.path.join(ROOT, "outbox", "q42_panel_stats_order_20261211.csv")
PX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")
CS = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
OUT = os.path.join(ROOT, "data", "census_full", "q31", "q42_panel_stats_v1_20261211.csv")


def main() -> int:
    print("[Q42 の納品の点検(層 × コマの統計量 500行)]")
    want = open(SHAF, encoding="utf-8").read().split()[0]
    ok = hashlib.sha256(open(IN, "rb").read()).hexdigest() == want
    print(f"    sha256 一致: {ok}")
    if not ok:
        return 1
    o = list(csv.DictReader(open(ORDER, encoding="utf-8")))
    c = list(csv.DictReader(open(IN, encoding="utf-8-sig")))
    k = lambda r: (r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])
    bad = collections.Counter()
    if [k(r) for r in o] != [k(r) for r in c]:
        bad["行の鍵・順が発注と違う"] += 1
    need = {(r["page_path"], r["layer_id"]) for r in c}
    px = {}
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        if (r["page_path"], r["layer_id"]) in need:
            px[(r["page_path"], r["layer_id"])] = r["n_px_a_gt0"]
    bad["n_ink_layer が census の画素の表と違う"] += sum(r["n_ink_layer"] != px.get((r["page_path"], r["layer_id"])) for r in c)
    bad = +bad
    if bad:
        for a, b in bad.items():
            print(f"    **食い違い** {a} {b}")
        return 1
    cs = {r["page_path"]: r for r in csv.DictReader(open(CS, encoding="utf-8"))}
    older = lambda p: int(cs.get(p, {}).get("bytes_differ") == "1" and cs[p]["newest_in_group"] == "0")
    out = [{**r, "layer_author_label": oo["layer_author_label"], "content_same_older": older(r["page_path"])} for r, oo in zip(c, o)]
    st = collections.Counter(r["status"] for r in out)
    print(f"    500 行の鍵と順は発注どおり / n_ink_layer = census の数(層 {len(need)})。状態: " + " / ".join(f"{a} {b}" for a, b in st.most_common()))
    meas = [r for r in out if r["status"] == "計れた"]
    print(f"    計れた行の札: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["layer_author_label"] for r in meas).most_common()))
    print(f"    中身が同じ頁 v1 の古い方の頁の行 {sum(r['content_same_older'] for r in out)}(うち計れた {sum(r['content_same_older'] for r in meas)})。落とさず印")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)。0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
