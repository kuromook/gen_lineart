#!/usr/bin/env python
"""**Q43 の納品(作者の札の無い名前 effect の層 × コマの統計量 1,729行)を census の表と照らし、印の列を足した写しを作る**
(抽出側の納品 `deliver_q43_panel_stats_20261211.md`。Q42 の点検の器具の写し)。
Q42 との違い: 自身のマスクを持つ層(1)は、納品の数がマスク > 0 で数えた後の値なので、census の `n_px_a_gt0_own_mask`(マスク ≥ 128)と
比べ、差を印字する(縁の画素の分。食い違いとは数えない)。非表示の層は落とさず `hidden_self_or_ancestor` で印。

- 点検: sha256 / 行の鍵と順 = 発注の一覧 / `n_ink_layer` = census の画素の表の `n_px_a_gt0`(113層とも自身のマスクなしなので完全一致のはず)/
  状態ごとの数(計れた・コマの中の墨 0)
- 印の列(落とさない): `content_same_older`(中身が同じ頁 v1 でバイトの違う組の古い方の頁)/ `layer_author_label`(一覧から)
- 出力(非公開): `data/census_full/q31/q43_panel_stats_v1_20261211.csv`(納品の列 + 印の列)。納品の表はそのまま置く

    ./venv/bin/python tools/census/q42_panel_stats_check_20261211.py
"""
import collections
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "q31", "q43d")
IN = os.path.join(D, "q43_panel_stats_20261211.csv")
SHAF = os.path.join(D, "q43_panel_stats_20261211.sha256")
ORDER = os.path.join(ROOT, "outbox", "q43_panel_stats_order_20261211.csv")
PX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")
CS = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
OUT = os.path.join(ROOT, "data", "census_full", "q31", "q43_panel_stats_v1_20261211.csv")


def main() -> int:
    print("[Q43 の納品の点検(層 × コマの統計量 1,729行)]")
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
            px[(r["page_path"], r["layer_id"])] = r
    own = lambda x: x["has_own_mask"] in ("True", "1")
    hid = lambda x: not (x["self_shown"] in ("True", "1") and x["ancestors_shown"] in ("True", "1"))
    bad["census の画素の表に無い層"] += sum((r["page_path"], r["layer_id"]) not in px for r in c)
    bad["n_ink_layer が census の画素の表と違う(自身のマスクなし)"] += sum(
        r["n_ink_layer"] != px[(r["page_path"], r["layer_id"])]["n_px_a_gt0"] for r in c
        if (r["page_path"], r["layer_id"]) in px and not own(px[(r["page_path"], r["layer_id"])]))
    for k in sorted({(r["page_path"], r["layer_id"]) for r in c if (r["page_path"], r["layer_id"]) in px and own(px[(r["page_path"], r["layer_id"])])}):
        n = next(int(r["n_ink_layer"]) for r in c if (r["page_path"], r["layer_id"]) == k)
        m = int(px[k]["n_px_a_gt0_own_mask"])
        print(f"    自身のマスクの層 L{k[1]}: 納品(マスク > 0){n:,} / census(マスク ≥ 128){m:,} / 差 {n - m:+,}(縁の画素、食い違いとは数えない)/ マスク前 {int(px[k]['n_px_a_gt0']):,}")
    bad = +bad
    if bad:
        for a, b in bad.items():
            print(f"    **食い違い** {a} {b}")
        return 1
    cs = {r["page_path"]: r for r in csv.DictReader(open(CS, encoding="utf-8"))}
    older = lambda p: int(cs.get(p, {}).get("bytes_differ") == "1" and cs[p]["newest_in_group"] == "0")
    out = [{**r, "content_same_older": older(r["page_path"]), "hidden_self_or_ancestor": int(hid(px[(r["page_path"], r["layer_id"])])),
            "has_own_mask": int(own(px[(r["page_path"], r["layer_id"])]))} for r in c]
    st = collections.Counter(r["status"] for r in out)
    print(f"    {len(c):,} 行の鍵と順は発注どおり / n_ink_layer = census の数(自身のマスクの無い層。層 {len(need)})。状態: " + " / ".join(f"{a} {b}" for a, b in st.most_common()))
    meas = [r for r in out if r["status"] == "計れた"]
    print(f"    非表示の層の行 {sum(r['hidden_self_or_ancestor'] for r in out)}(層 {len({(r['page_path'], r['layer_id']) for r in out if r['hidden_self_or_ancestor']})})/ 自身のマスクの層の行 {sum(r['has_own_mask'] for r in out)}。落とさず印")
    nolay = {(r["page_path"], r["layer_id"]) for r in out} - {(r["page_path"], r["layer_id"]) for r in meas}
    print(f"    一覧のどのコマにも墨が無い層 {len(nolay)}")
    print(f"    中身が同じ頁 v1 の古い方の頁の行 {sum(r['content_same_older'] for r in out)}(うち計れた {sum(r['content_same_older'] for r in meas)})。落とさず印")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)。0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
