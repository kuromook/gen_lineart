#!/usr/bin/env python
"""**Q43 の発注の一覧を census の表と照らし、抽出側へ送る形にする**(Track Q の頼み
`note_q_census_q43_panel_stats_order_20261211.md`: 作者の札の無い名前 effect の層 × コマの位置の統計量。Q42 と同じ列・器具)。
Q42 の器具 `q42_panel_stats_order_20261211.py` の写しで、違うのは: 層は作者の札が**無い**こと(v3・Q41 に無く、
`layer_author_label` は空)/ 層が名前 effect の層の一覧(Q31)に在ること / Q42 の評価に出た作品(Q の印字の T1・T2)と重ならないこと /
写しの組の遅い方・中身が同じ頁 v1 の古い方が 0(Q の落とし)であること。既知のセルは無い(Q42 の作品を外した母集団なので)。

画は開かない(コマのマスクの画はファイルの sha256 を照らして束ねるだけ)。
- 点検: sha256 / 鍵 (page_path, layer_id, panel_layer_id, comp_idx) の重複 / コマが `panels_v2` に在り bbox・mask_file が同じ・
  excluded でも全面でもない / マスクの画のファイルの sha256 = `panels_v2.mask_sha256` / 層が名前 effect の札の表 v3 に在り
  `layer_author_label` = v3 の `author_class_v2` / 恒久除外の頁 0 / 層が census の画素の表に在り描いた画素 > 0 /
  既知のセル(q41_r08・q41_r22 の鍵)が一覧に在る
- 印字(落とさない): 中身が同じ頁 v1 の古い方・写しの組の遅い方の頁の行の数、層の表示・自身のマスクの数
- 出力: `outbox/q42_panel_stats_order_20261211.csv`(Q の列 + `mask_png`(束の中の名前)・`mask_sha256`)と
  `outbox/q42_panel_masks_20261211/`(マスクの画 223、名前を平らにした写し)+ sha256

    ./venv/bin/python tools/census/q42_panel_stats_order_20261211.py
"""
import collections
import csv
import hashlib
import json
import os
import shutil
import sys

import duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN = os.path.join(ROOT, "data", "census_full", "q31", "q43_panel_stats_order_20261211.csv")  # Q の一覧(inbox から移した)
SHA = "e1283691c9d7036a"
Q42 = os.path.join(ROOT, "data", "census_full", "q31", "q42_panel_stats_order_20261211.csv")
# Q の「Q42 の評価に出た作品」= Q の結果の印字の T1・T2 の行の作品(Q の器具 tools/exclusion/q43_population.py と同じ読み)
Q42_EVAL = os.path.join(os.path.dirname(ROOT), "lineart-layer-exclusion", "data", "q42", "q42_result_print_20261211.txt")
Q31 = os.path.join(ROOT, "outbox", "q31_effect_layers_a3r_order_20261125.csv")
PC = os.path.join(os.path.dirname(ROOT), "lineart-panel-cut")
V3 = os.path.join(ROOT, "data", "census_full", "q31", "q_effect_author_labels_v3_20261210.csv")
Q41 = os.path.join(ROOT, "data", "census_full", "q31", "q41_author_panel_labels_20261210.csv")
PX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")
CS = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")
PDB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")
OUT = os.path.join(ROOT, "outbox", "q43_panel_stats_order_20261211.csv")
OUT_M = os.path.join(ROOT, "outbox", "q43_panel_masks_20261211")
KNOWN = ()


def fsha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def main() -> int:
    print("[Q43 の発注の一覧の点検(Track Q の頼み 12-11)]")
    s = fsha(IN)
    print(f"    sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    q = rd(IN)
    key = lambda r: (r["page_path"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["comp_idx"]))
    bad = collections.Counter()
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    c = duckdb.connect(PDB, read_only=True)
    pan = {(p, l, k): (list(b), mf, ms, ex, fc) for p, l, k, b, mf, ms, ex, fc in c.execute(
        "select page_path, layer_id, comp_idx, bbox, mask_file, mask_sha256, excluded, full_canvas from panels_v2").fetchall()}
    v3 = {(r["page_path"], int(r["layer_id"])): r for r in rd(V3)}
    excl = exclusions.load()
    need = {(r["page_path"], r["layer_id"]) for r in q}
    px = {}
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        if (r["page_path"], r["layer_id"]) in need:
            px[(r["page_path"], r["layer_id"])] = r
    q41l = {(r["page_path"], int(r["layer_id"])) for r in rd(Q41)}
    q31 = {(r["page_path"], int(r["layer_id"])) for r in rd(Q31) if r.get("layer_id")}
    q42w = {l.split()[3] for l in open(Q42_EVAL, encoding="utf-8") if l.startswith("  T1 ") or l.startswith("  T2 ")}
    q42all = {r["page_path"].split("\\")[3] for r in rd(Q42)}
    ov = collections.Counter(r["page_path"].split("\\")[3] for r in q if r["page_path"].split("\\")[3] in q42all - q42w)
    print(f"    Q42 の評価に出た作品 {len(q42w)}(Q の印字から)/ Q42 の一覧の作品 {len(q42all)}。Q42 の一覧に在るが評価に出ていない作品の行(Q の定めどおり入る): {dict(ov)}")
    msha = {}
    for r in q:
        pk = (r["page_path"], int(r["panel_layer_id"]), int(r["comp_idx"]))
        if pk not in pan:
            bad["panels_v2 に無いコマ"] += 1; continue
        b, mf, ms, ex, fc = pan[pk]
        if json.loads(r["panel_bbox"]) != b:
            bad["bbox が panels_v2 と違う"] += 1
        if r["panel_mask_file"] != mf:
            bad["mask_file が panels_v2 と違う"] += 1
        if ex or fc:
            bad["excluded か全面のコマ"] += 1
        f = os.path.normpath(os.path.join(PC, r["panel_mask_file"]))
        if not os.path.exists(f):
            bad["マスクの画が無い"] += 1; continue
        if mf not in msha:
            msha[mf] = fsha(f)
        if msha[mf] != ms:
            bad["マスクの画の sha256 が panels_v2 と違う"] += 1
        lk = (r["page_path"], int(r["layer_id"]))
        if lk in v3 or lk in q41l:
            bad["作者の札の在る層(v3・Q41)"] += 1
        if r["layer_author_label"]:
            bad["layer_author_label が空でない"] += 1
        if lk not in q31:
            bad["名前 effect の層の一覧に無い"] += 1
        if r["page_path"].split("\\")[3] in q42w:
            bad["Q42 の作品と重なる"] += 1
        if r["page_path"] in excl:
            bad["恒久除外の頁"] += 1
        x = px.get((r["page_path"], r["layer_id"]))
        if x is None or int(x["n_px_a_gt0"] or 0) <= 0:
            bad["画素の表に無いか描いた画素 0"] += 1
    q41 = {r["item_id"]: (r["page_path"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["comp_idx"])) for r in rd(Q41)}
    keys = {key(r) for r in q}
    for k in KNOWN:
        ok = q41.get(k) in keys
        print(f"    既知のセル {k}: 一覧に在る {ok}")
        if not ok:
            bad[f"既知のセル {k} が無い"] += 1
    cs = {r["page_path"]: r for r in rd(CS)}
    cp = {r["page_path"]: r for r in rd(COPIES)}
    old = sum(1 for r in q if cs.get(r["page_path"], {}).get("bytes_differ") == "1" and cs[r["page_path"]]["newest_in_group"] == "0")
    late = sum(1 for r in q if cp.get(r["page_path"], {}).get("copy_group") and cp[r["page_path"]]["earliest_in_group"] != "1")
    lay = {(r["page_path"], r["layer_id"]) for r in q}
    hid = sum(1 for k in lay if not (px[k]["self_shown"] in ("True", "1") and px[k]["ancestors_shown"] in ("True", "1")))
    own = sum(1 for k in lay if px[k]["has_own_mask"] in ("True", "1"))
    print(f"    {len(q)} 行 / 層 {len(lay)} / 頁 {len({r['page_path'] for r in q})} / コマのマスクの画 {len(msha)}")
    print(f"    落とさず印字: 中身が同じ頁 v1 の古い方の頁の行 {old} / 写しの組の遅い方の頁の行 {late} / 層: 非表示(自身か祖先) {hid}・自身のマスク {own}")
    print(f"    作品 {len({r['page_path'].split(chr(92))[3] for r in q})}(Q42 の評価に出た作品と重ならない)")
    if old or late:
        bad["写しの遅い方・中身が同じ頁の古い方が在る"] += 1
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    os.makedirs(OUT_M, exist_ok=True)
    name = {}
    for mf in sorted(msha):
        n = os.path.basename(mf)
        if n in name.values():
            n = hashlib.sha256(mf.encode()).hexdigest()[:8] + "_" + n
        name[mf] = n
        shutil.copyfile(os.path.normpath(os.path.join(PC, mf)), os.path.join(OUT_M, n))
    with open(OUT_M + ".sha256", "w", encoding="utf-8") as fh:
        for mf in sorted(msha):
            fh.write(f"{msha[mf]}  {name[mf]}\n")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(q[0]) + ["mask_png", "mask_sha256"])
        w.writeheader()
        for r in q:
            w.writerow({**r, "mask_png": name[r["panel_mask_file"]], "mask_sha256": msha[r["panel_mask_file"]]})
    print(f"    → {OUT}({len(q)} 行)/ {OUT_M}(画 {len(name)})。0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
