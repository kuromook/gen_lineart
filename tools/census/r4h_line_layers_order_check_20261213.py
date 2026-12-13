#!/usr/bin/env python
"""**R4h の「線の候補」の層の画(RGBA)の発注の一覧を census の表と照らす**(R の頼み 2026-12-13)。

点検(食い違いは止まる): 鍵の重複 / 頁が .clip / 恒久除外 0 / census の画素の表に在る /
頼み手の表示の列(`self_shown`・`ancestors_shown`)が census の画素の表と同じ(頼み手の本文の事実も照らす、基本法 §4)。
印字(止まらない): 前の走行の描けた/描けなかった・描いた画素 0・非表示(自身か祖先)・自身のマスク・
写しの組の遅い方・中身が同じ頁 v1 の古い方。

    ./venv/bin/python tools/census/r4h_line_layers_order_check_20261213.py <一覧.csv>
"""
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
PX = os.path.join(F, "full_clip_pixels_layers_merged.csv")
CS = os.path.join(F, "content_same_pages_v1_20261210.csv")
COPIES = os.path.join(F, "page_file_copies_20261123.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def t(v):
    return v in ("True", "1")


def main() -> int:
    path = sys.argv[1]
    print(f"[R4h の層の画の発注の一覧の点検: {os.path.basename(path)}]")
    print(f"    sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]}")
    o = rd(path)
    bad = collections.Counter()
    note = collections.Counter()
    keys = [(r["page_path"], r["layer_id"]) for r in o]
    if len(set(keys)) != len(keys):
        bad["層の重複"] += 1
    excl = exclusions.load()
    bad["恒久除外の頁"] += sum(p in excl for p, _ in keys)
    bad["頁が .clip でない"] += sum(not p.lower().endswith(".clip") for p, _ in keys)
    need = set(keys)
    px = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(PX, encoding="utf-8"))
          if (r["page_path"], r["layer_id"]) in need}
    bad["画素の表に無い"] += len(need - set(px))
    for r in o:
        x = px.get((r["page_path"], r["layer_id"]))
        if not x:
            continue
        if t(x["self_shown"]) != (r["self_shown"] == "1") or t(x["ancestors_shown"]) != (r["ancestors_shown"] == "1"):
            bad["表示の列が census と違う"] += 1
        if x["render_status"] != "描いた":
            note[f"前の走行で描けなかった({x['render_status']})"] += 1
        elif int(x["n_px_a_gt0"] or 0) == 0:
            note["描いた画素 0"] += 1
        if not (t(x["self_shown"]) and t(x["ancestors_shown"])):
            note["非表示(自身か祖先)"] += 1
        if t(x["has_own_mask"]):
            note["自身のマスク"] += 1
    cs = {r["page_path"]: r for r in rd(CS)}
    cp = {r["page_path"]: r for r in rd(COPIES)}
    pages = {p for p, _ in keys}
    note["頁: 写しの組の遅い方"] = sum(bool(cp.get(p, {}).get("copy_group")) and cp[p]["earliest_in_group"] != "1" for p in pages)
    note["頁: 中身が同じ頁 v1 の古い方"] = sum(cs.get(p, {}).get("bytes_differ") == "1" and cs[p]["newest_in_group"] == "0" for p in pages)
    print(f"    層 {len(keys)} / 頁 {len(pages)}")
    for k, v in note.items():
        print(f"    印字 {k} {v}")
    px_n = sorted(int(x["n_px_a_gt0"] or 0) for x in px.values() if x["render_status"] == "描いた")
    if px_n:
        print(f"    描いた画素(前の走行・原寸、描けた {len(px_n)} 層): 最小 {px_n[0]:,} / 中央 {px_n[len(px_n) // 2]:,} / 最大 {px_n[-1]:,}")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    print("    0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
