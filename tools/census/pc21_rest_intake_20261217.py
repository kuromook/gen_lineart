#!/usr/bin/env python
"""**PC21 の bakugi の残り 554頁の納品の受け入れの照合**(`deliver_pc21_bakugi_rest_images_20261216.md`、発注
`push_census_order_pc21_bakugi_rest_images_20261216.md`)。画は開かない(ファイルの在る無しだけ見る)。

照合: 鍵と順が発注の一覧と同じ / 描いた行のファイル(と灰の地の版)が束に在り、束に対応表に無い PNG が無い /
非表示の印が一覧と同じ / 前の走行で描いた層の画素の数が一覧と同じ(違う層は、自身のマスクの前の数と同じか・
取り込んだ画像の層か、で訳を数える。**同じ抽出側の器具の数で独立ではない**、条例5)。

    ./venv/bin/python tools/census/pc21_rest_intake_20261217.py <束のフォルダー>
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORDER = os.path.join(ROOT, "outbox", "pc21_bakugi_rest_images_order_20261216.csv")
IMPORTED = {("r144", "20"), ("r144", "21"), ("r150", "18"), ("r150", "19"), ("r151", "24")}  # 納品の本文が挙げた取り込んだ画像の層


def main() -> int:
    d = sys.argv[1]
    chk = list(csv.DictReader(open(os.path.join(d, "pc21_bakugi_rest_images_check_20261216.csv"), encoding="utf-8")))
    o = list(csv.DictReader(open(ORDER, encoding="utf-8")))
    bad = collections.Counter()
    print(f"[PC21 の残り 554頁の受け入れ] 対応表 {len(chk):,} 行 / 発注 {len(o):,} 行")
    bad["行の数が違う"] += len(chk) != len(o)
    bad["鍵か順が違う"] += sum((a["q"], a["kind"], a["page_path"], a["layer_id"]) != (b["q"], b["kind"], b["page_path"], b["layer_id"])
                            for a, b in zip(chk, o))
    print("    状態: " + " / ".join(f"{k} {s} {n:,}" for (k, s), n in sorted(collections.Counter((r['kind'], r['status']) for r in chk).items())))
    files = {f for f in os.listdir(d) if f.endswith(".png")}
    named = {r["file"] for r in chk if r["file"]} | {r["grey_file"] for r in chk if r["grey_file"]}
    bad["対応表のファイルが束に無い"] += len(named - files)
    bad["束に対応表に無い PNG"] += len(files - named)
    print(f"    PNG {len(files):,}(頁 {sum(r['kind'] == 'page' and bool(r['file']) for r in chk)} / 層 {sum(r['kind'] == 'layer' and bool(r['file']) for r in chk):,} / 灰の地 {sum(bool(r['grey_file']) for r in chk)})")
    lay = [(a, b) for a, b in zip(chk, o) if a["kind"] == "layer"]
    bad["非表示の印が一覧と違う"] += sum(int(a["hidden_self_or_ancestor"] or 0) != int(b["hidden"]) for a, b in lay)
    print(f"    非表示 {sum(int(a['hidden_self_or_ancestor'] or 0) for a, _ in lay)}(一覧 {sum(int(b['hidden']) for _, b in lay)})")
    c = collections.Counter()
    for a, b in lay:
        if b["prior_status"] != "描いた":
            c[f"前は描けなかった → {a['status']}"] += 1
            continue
        if a["status"] != "描いた":
            c["前は描いた → 今回描いていない"] += 1
            continue
        if a["n_px_alpha_gt0_masked"] == b["n_px_a_gt0"]:
            c["前は描いた・数が同じ"] += 1
        elif a["n_px_alpha_gt0_unmasked"] == b["n_px_a_gt0"] and a["has_own_mask"] in ("1", "True"):
            c["前は描いた・数はマスクの前と同じ(自身のマスク)"] += 1
        elif (a["q"], a["layer_id"]) in IMPORTED:
            c["前は描いた・数が違う(取り込んだ画像の層)"] += 1
        else:
            c["前は描いた・数が違い訳が無い"] += 1
    for k, n in sorted(c.items()):
        print(f"    {k} {n:,}")
    bad["前は描いた → 今回描いていない"] += c["前は描いた → 今回描いていない"]
    bad["前は描いた・数が違い訳が無い"] += c["前は描いた・数が違い訳が無い"]
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
