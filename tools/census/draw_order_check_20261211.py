#!/usr/bin/env python
"""**名前 effect の層の画の発注の一覧(頁 + 層)を census の表と照らす**(Q43 の画の発注から。Q40 は手で照らした形を器具にした)。

点検(食い違いは止まる): 鍵の重複 / 頁の行と層の行が対になる(q ごとに頁 1・層 1、同じ頁)/ 層が名前 effect の層の一覧(Q31)に在る /
作者の札の表(名前 effect v3・Q41・層 × コマ v3(Q43・Q44)・Q35・Q36〜Q39)に無い / 恒久除外 0 / 写しの組の遅い方 0 / 中身が同じ頁 v1 の古い方 0 /
census の画素の表に在りラスタ(描いた)・描いた画素 > 0 / 頁が .clip / `--pop` を渡したら層がその一覧に在る。
印字(止まらない): 非表示(自身か祖先)・自身のマスク・クリッピングの層の数。

    ./venv/bin/python tools/census/draw_order_check_20261211.py <一覧.csv> [--pop <母集団の一覧.csv>]
"""
import argparse
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
Q31 = os.path.join(ROOT, "outbox", "q31_effect_layers_a3r_order_20261125.csv")
LABELS = [os.path.join(F, "q31", "q_effect_author_labels_v3_20261210.csv"),
          os.path.join(F, "q31", "q41_author_panel_labels_20261210.csv"),
          os.path.join(F, "q31", "q_effect_author_panel_labels_v3_20261212.csv"),  # Q41 + Q43 + Q44
          os.path.join(F, "q35", "q35_author_labels_20261207.csv"),
          os.path.join(F, "kk", "kk_author_labels_q36_q38_20261209.csv"),
          os.path.join(F, "kk", "q39_author_labels_20261210.csv")]
PX = os.path.join(F, "full_clip_pixels_layers_merged.csv")
CS = os.path.join(F, "content_same_pages_v1_20261210.csv")
COPIES = os.path.join(F, "page_file_copies_20261123.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("order")
    ap.add_argument("--pop")
    a = ap.parse_args()
    print(f"[画の発注の一覧の点検: {os.path.basename(a.order)}]")
    print(f"    sha256 {hashlib.sha256(open(a.order, 'rb').read()).hexdigest()[:16]}")
    o = rd(a.order)
    bad = collections.Counter()
    by = collections.defaultdict(list)
    for r in o:
        by[r["q"]].append(r)
    for q, v in by.items():
        kinds = sorted(r["kind"] for r in v)
        if kinds != ["layer", "page"] or len({r["page_path"] for r in v}) != 1:
            bad["頁と層の行が対にならない"] += 1
    lay = [(r["page_path"], int(r["layer_id"])) for r in o if r["kind"] == "layer"]
    if len(set(lay)) != len(lay):
        bad["層の重複"] += 1
    q31 = {(r["page_path"], int(r["layer_id"])) for r in rd(Q31) if r.get("layer_id")}
    lab = {(r["page_path"], int(r["layer_id"])) for f in LABELS for r in rd(f)}
    excl = exclusions.load()
    cs = {r["page_path"]: r for r in rd(CS)}
    cp = {r["page_path"]: r for r in rd(COPIES)}
    bad["名前 effect の層の一覧に無い"] += sum(k not in q31 for k in lay)
    bad["作者の札の在る層"] += sum(k in lab for k in lay)
    bad["恒久除外の頁"] += sum(p in excl for p, _ in lay)
    bad["写しの組の遅い方"] += sum(bool(cp.get(p, {}).get("copy_group")) and cp[p]["earliest_in_group"] != "1" for p, _ in lay)
    bad["中身が同じ頁 v1 の古い方"] += sum(cs.get(p, {}).get("bytes_differ") == "1" and cs[p]["newest_in_group"] == "0" for p, _ in lay)
    bad["頁が .clip でない"] += sum(not p.lower().endswith(".clip") for p, _ in lay)
    if a.pop:
        pop = {(r["page_path"], int(r["layer_id"])) for r in rd(a.pop)}
        bad["母集団の一覧に無い"] += sum(k not in pop for k in lay)
    need = {(p, str(i)) for p, i in lay}
    px = {}
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        if (r["page_path"], r["layer_id"]) in need:
            px[(r["page_path"], r["layer_id"])] = r
    bad["画素の表に無い"] += len(need) - len(px)
    bad["描いた画素 0 か描けなかった"] += sum(not (x["render_status"] == "描いた" and int(x["n_px_a_gt0"] or 0) > 0) for x in px.values())
    t = lambda v: v in ("True", "1")
    hid = sum(not (t(x["self_shown"]) and t(x["ancestors_shown"])) for x in px.values())
    own = sum(t(x["has_own_mask"]) for x in px.values())
    clip = sum(x.get("clip_raw", "0") not in ("0", "", None) for x in px.values()) if px and "clip_raw" in next(iter(px.values())) else "列なし"
    print(f"    {len(by)} 問 / 層 {len(lay)} / 頁 {len({p for p, _ in lay})}。印字: 非表示(自身か祖先) {hid} / 自身のマスク {own} / クリッピング {clip}")
    px_n = sorted(int(x["n_px_a_gt0"]) for x in px.values())
    if px_n:
        print(f"    描いた画素(原寸): 最小 {px_n[0]:,} / 中央 {px_n[len(px_n) // 2]:,} / 最大 {px_n[-1]:,}")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    print("    0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
