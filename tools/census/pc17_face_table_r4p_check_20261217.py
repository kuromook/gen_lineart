#!/usr/bin/env python
"""**panel-cut の面の表 r4p 版の受け取りの照合**(`reply_pc_r_census_r4p_face_table_delivered_20261217.md`)。
面の表は panel-cut の器具の出力で、census は作らない。照らすのは census の側の表と言えることだけ:
sha256 / 行の数 / 鍵の重複 / 頁が R4p の画の便の 59頁の中 / 層が R4p の便の一覧に在り、その種類が表の `fill_kind` と合う /
面のある層のうち R4p の便で空とされた層 0(空のマスクから面は出ないはず)。

    ./venv/bin/python tools/census/pc17_face_table_r4p_check_20261217.py <face_table_r4p.jsonl>
"""
import collections
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHK = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc4_r4p_layers", "pc_order4_r4p_layers_check_20261216.csv")
SHA = "f598084bf157728440d52f74cb331d02e4e0df0928e24a1c280a48e1eb7065eb"
N = 459216


def main() -> int:
    p = sys.argv[1]
    bad = collections.Counter()
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"[面の表 r4p 版] sha256 {h[:16]}…(便の値と{'同じ' if h == SHA else '違う'})")
    bad["sha が便と違う"] += h != SHA
    chk = list(csv.DictReader(open(CHK, encoding="utf-8")))
    lay = {(r["page_path"], r["layer_id"]): r for r in chk if r["kind"] != "page"}
    pages = {r["page_path"] for r in chk if r["kind"] == "page"}
    keys, n = set(), 0
    kinds, era, pg, lk, mism = collections.Counter(), collections.Counter(), set(), collections.Counter(), collections.Counter()
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        n += 1
        k = (r["page_path"], r["layer_id"], r["panel_layer_id"], r["panel_comp_idx"], r["comp_idx"])
        bad["鍵の重複"] += k in keys
        keys.add(k)
        kinds[r["fill_kind"]] += 1
        era[r["era"]] += 1
        pg.add(r["page_path"])
        lk[(r["page_path"], str(r["layer_id"]))] = r["fill_kind"]
    print(f"    行 {n:,}(便の値 {N:,})/ 頁 {len(pg)} / 層 {len(lk):,}")
    bad["行の数が便と違う"] += n != N
    print("    種類: " + " / ".join(f"{k} {v:,}" for k, v in kinds.most_common()) + " / 時期: " + " / ".join(f"{k} {v:,}" for k, v in sorted(era.items())))
    bad["R4p の 59頁の外の頁"] += len(pg - pages)
    print(f"    R4p の 59頁のうち面のある頁 {len(pg & pages)}")
    for k, fk in lk.items():
        c = lay.get(k)
        if c is None:
            mism["R4p の便の一覧に無い層"] += 1
            continue
        mism[f"{fk} × 便の {c['kind']}"] += 1
        if c["state"] not in ("描けた", "書けた"):
            mism["便で空の層に面がある"] += 1
    print("    層の種類 × R4p の便の種類: " + " / ".join(f"{k} {v:,}" for k, v in sorted(mism.items())))
    bad["R4p の便の一覧に無い層"] += mism["R4p の便の一覧に無い層"]
    bad["便で空の層に面がある"] += mism["便で空の層に面がある"]
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
