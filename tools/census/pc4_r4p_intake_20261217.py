#!/usr/bin/env python
"""**PC の便4(R4p)の納品の受け入れの照合**(`deliver_pc_order4_r4p_layers_20261216.md`、発注
`push_census_order_pc4_r4p_layers_59pages_20261216.md`)。画は開かない(ファイルの在る無しだけ見る)。

照合: 鍵と順が発注の一覧と同じ / 画を書いた行のファイルが束に在り、書かない行のファイルが無い /
非表示の印が一覧と同じ / line・ink の α > 0 の数と自身のマスク ≥ 128 の数が census の画素の表と同じ
(**同じ抽出側の器具の数で独立ではない**、条例5)/ 空の数を発注の見込みと並べ、見込みの定めごとに引き直す。

    ./venv/bin/python tools/census/pc4_r4p_intake_20261217.py <束のフォルダー>
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORDER = os.path.join(ROOT, "outbox", "pc_order4_r4p_layers_images_order_20261216.csv")
PX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")


def main() -> int:
    d = sys.argv[1]
    chk = list(csv.DictReader(open(os.path.join(d, "pc_order4_r4p_layers_check_20261216.csv"), encoding="utf-8")))
    o = list(csv.DictReader(open(ORDER, encoding="utf-8")))
    bad = collections.Counter()
    print(f"[PC 便4 R4p の受け入れ] 対応表 {len(chk):,} 行 / 発注 {len(o):,} 行")
    bad["行の数が違う"] += len(chk) != len(o)
    key = lambda r: (r["kind"], r["page_id"], r["page_path"], r["layer_id"])
    bad["鍵か順が違う"] += sum(key(a) != key(b) for a, b in zip(chk, o))
    files = set(os.listdir(d))
    st = collections.Counter((r["kind"], r["state"]) for r in chk)
    print("    状態: " + " / ".join(f"{k} {s} {n:,}" for (k, s), n in sorted(st.items())))
    W = ("描いた", "描けた", "書けた")  # 頁は 描いた、層は 描けた(line・ink)・書けた(マスク)
    wrote = [r for r in chk if r["file"] and r["state"] in W]
    bad["書いた行のファイルが無い"] += sum(r["file"] not in files for r in wrote)
    bad["書かない行にファイル名"] += sum(bool(r["file"]) and r["state"] not in W for r in chk)
    pngs = {f for f in files if f.endswith(".png")}
    bad["対応表に無い PNG"] += len(pngs - {r["file"] for r in wrote})
    print(f"    PNG {len(pngs):,} / 書いた行 {len(wrote):,}")
    lay = [(a, b) for a, b in zip(chk, o) if a["kind"] != "page"]
    bad["非表示の印が一覧と違う"] += sum(a["hidden_self_or_ancestor"] != b["hidden_self_or_ancestor"] for a, b in lay)
    print(f"    非表示 {sum(a['hidden_self_or_ancestor'] == '1' for a, _ in lay)}(" + " ".join(
        f"{k} {n}" for k, n in collections.Counter(a['kind'] for a, _ in lay if a['hidden_self_or_ancestor'] == '1').items()) + ")")
    need = {(a["page_path"], a["layer_id"]) for a, _ in lay}
    px = {}
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        k = (r["page_path"], r["layer_id"])
        if k in need:
            px[k] = r
    bad["画素の表に無い層"] += len(need - set(px))
    # 表示の印は画素の表とも
    bad["非表示の印が画素の表と違う"] += sum(
        int(a["hidden_self_or_ancestor"]) != int(not (px[(a["page_path"], a["layer_id"])]["self_shown"] in ("True", "1")
                                                      and px[(a["page_path"], a["layer_id"])]["ancestors_shown"] in ("True", "1")))
        for a, _ in lay)
    li = [a for a, _ in lay if a["kind"] in ("line", "ink_layer")]
    cmp = collections.Counter()
    for a in li:
        x = px[(a["page_path"], a["layer_id"])]
        if x["render_status"] != "描いた":
            cmp["画素の表で描いていない・納品は空" if a["state"] not in W else "画素の表で描いていない・納品は描けた"] += 1
            continue
        cmp["α>0 同じ" if int(a["n_px_alpha_gt0"] or 0) == int(x["n_px_a_gt0"] or 0) else "α>0 違う"] += 1
        if a["has_own_mask"] == "1":
            cmp["自身のマスク≥128 同じ" if a["n_px_alpha_gt0_own_mask_ge128"] == x["n_px_a_gt0_own_mask"] else "自身のマスク≥128 違う"] += 1
        cmp["自身のマスクの有無 同じ" if (a["has_own_mask"] == "1") == (x["has_own_mask"] in ("True", "1")) else "自身のマスクの有無 違う"] += 1
    print("    line・ink と画素の表: " + " / ".join(f"{k} {n:,}" for k, n in sorted(cmp.items())))
    for k in ("α>0 違う", "自身のマスク≥128 違う", "自身のマスクの有無 違う", "画素の表で描いていない・納品は描けた"):
        bad[k] += cmp[k]
    print("    空の見込み(発注 803・93・43)をどの列が出すか:")
    for kind in ("tone_mask", "fill_mask", "ink_layer"):
        rows = [a for a, _ in lay if a["kind"] == kind]
        emp = {(a["page_path"], a["layer_id"]) for a in rows if a["state"] not in W}
        cands = {
            "画素の表 n_px_a_gt0 = 0": lambda x: int(x["n_px_a_gt0"] or 0) == 0,
            "画素の表 n_px_own_mask_ge128 = 0": lambda x: int(x["n_px_own_mask_ge128"] or 0) == 0,
            "画素の表 has_own_mask でない": lambda x: x["has_own_mask"] not in ("True", "1"),
        }
        print(f"      {kind}: 行 {len(rows):,} / 納品の空 {len(emp):,}")
        for nm, f in cands.items():
            s = {(a["page_path"], a["layer_id"]) for a in rows if f(px[(a["page_path"], a["layer_id"])])}
            print(f"        {nm}: {len(s):,}(納品の空と共通 {len(s & emp):,} / 列だけ {len(s - emp):,} / 納品だけ {len(emp - s):,})")
        if kind != "ink_layer":
            ms = collections.Counter((px[(a["page_path"], a["layer_id"])]["mask_status"], a["state"]) for a in rows)
            print("        画素の表 mask_status × 納品の状態: " + " / ".join(f"{m or '空欄'}×{s} {n}" for (m, s), n in ms.most_common()))
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
