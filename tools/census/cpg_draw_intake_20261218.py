#!/usr/bin/env python
"""**.cpg の層の画の納品の受け入れの照合**(Q50 便1 から。Q46〜Q49 と同じ器具の便に使える)。画は開かない。

照合(食い違いは止まる): 鍵と順が発注の一覧と同じ / 対応表の画(`file`・`grey_file`)が束に在り、束に対応表に無い PNG が無い /
`png_sha256` が .sha256 の値と同じ / 描けなかった行 0 / 層の描いた画素(`n_px_alpha_gt0`)が cs_v3 v2 の `n_px_canvas` と同じ
(**同じ抽出側の器具の数で独立ではない**、条例5)/ 表示の印(自身か祖先)が cs_v3 の `visible` を祖先まで歩いた値と同じ /
白の画素を持つ層の数が cs_v3 の `n_white` > 0 の数と同じ(画布の外も数える数。違っても訳を印字して止める)。

    ./venv/bin/python tools/census/cpg_draw_intake_20261218.py <一覧.csv> <束のフォルダー> <対応表.csv> <.sha256>
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAY = os.path.join(ROOT, "data", "census_full", "cs_v3", "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")


def main() -> int:
    order, d, tab, shaf = sys.argv[1:5]
    o = list(csv.DictReader(open(order, encoding="utf-8-sig")))
    c = list(csv.DictReader(open(tab, encoding="utf-8-sig")))
    bad = collections.Counter()
    print(f"[.cpg の画の受け入れ: {os.path.basename(d)}] 対応表 {len(c)} 行 / 発注 {len(o)} 行")
    bad["行の数"] += len(o) != len(c)
    bad["鍵と順"] += sum((a["q"], a["kind"], a["cpg_path"], a["index"]) != (b["q"], b["kind"], b["cpg_path"], b["index"]) for a, b in zip(o, c))
    sha = {}
    for line in open(shaf, encoding="utf-8"):
        h, f = line.strip().split(None, 1)
        sha[os.path.basename(f.lstrip("*").replace("\\", "/"))] = h
    files = {f for f in os.listdir(d) if f.endswith(".png")}
    named = {b["file"] for b in c if b["file"]} | {b["grey_file"] for b in c if b["grey_file"]}
    bad["対応表の画が束に無い"] += len(named - files)
    bad["束に対応表に無い PNG"] += len(files - named)
    bad["png_sha256 が .sha256 と違う"] += sum(sha.get(b["file"]) != b["png_sha256"] for b in c if b["file"] and b["png_sha256"])
    bad["描けなかった行"] += sum(b["status"] != "描いた" for b in c)
    pg = {b["cpg_path"] for b in c}
    cs = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(open(LAY, encoding="utf-8-sig")) if r["cpg_path"] in pg}

    def hidden(k):
        while k in cs:
            if cs[k]["visible"] == "0":
                return True
            if not cs[k]["parent_index"]:
                return False
            k = (k[0], cs[k]["parent_index"])
        return False

    lay = [b for b in c if b["kind"] == "layer"]
    bad["cs_v3 に無い層"] += sum((b["cpg_path"], b["index"]) not in cs for b in lay)
    lay = [b for b in lay if (b["cpg_path"], b["index"]) in cs]
    same = sum(int(b["n_px_alpha_gt0"] or -1) == int(cs[(b["cpg_path"], b["index"])]["n_px_canvas"] or 0) for b in lay)
    print(f"    層 {len(lay)}: 描いた画素が cs_v3 v2 の n_px_canvas と同じ {same} / 違う {len(lay) - same}")
    bad["描いた画素が n_px_canvas と違う"] += len(lay) - same
    hs = sum(hidden((b["cpg_path"], b["index"])) == (b["hidden_self_or_ancestor"] in ("1", "True")) for b in lay)
    print(f"    非表示(自身か祖先): 納品 {sum(b['hidden_self_or_ancestor'] in ('1', 'True') for b in lay)} / cs_v3 {sum(hidden((b['cpg_path'], b['index'])) for b in lay)} / 行ごとに同じ {hs}")
    bad["表示の印が cs_v3 と違う"] += len(lay) - hs
    wd = sum(int(b["n_white"] or 0) > 0 for b in lay)
    wc = sum(int(cs[(b["cpg_path"], b["index"])]["n_white"] or 0) > 0 for b in lay)
    print(f"    白の画素を持つ層: 納品 {wd} / cs_v3(画布の外も数える) {wc}")
    bad["白の画素を持つ層の数が違う"] += wd != wc
    print(f"    1画素も無い層 {sum(int(b['n_px_alpha_gt0'] or 0) == 0 for b in lay)} / 画の大きさ " + " / ".join(
        f"{w}×{h} {n}" for (w, h), n in collections.Counter((b['out_w'], b['out_h']) for b in c).most_common()))
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
