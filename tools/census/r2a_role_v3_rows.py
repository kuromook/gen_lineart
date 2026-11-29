#!/usr/bin/env python
"""**便R2a の20層の、層の役割の表 v3 と同じ列の行**(Track R の依頼 `note_census_order_r2a_role_v3_rows_20261129.md`、
登録 R2 追補4 `01f5f43`)。**新しい列ではない** —— v3(`layer_role_table.py`)の列を、v3 に無い層にも同じ関数で広げる。

列の出どころ(v3 と同じ関数):
- 構造の列: 構造 DB の同じ問い合わせ(`layer_role_table.py` と同じ select)。祖先・表示・並び・葉の数は同じ `page_order`
- `name_rule` は `stage_hearing.name_rule`、`textish` は `stage_hearing_answers.TEXTISH`、`empty_c` は `stage_hearing_round2_b.empty_c`
- **画素の列**: v3 は段の聞き取りの便ごとの画素の表から取った。v3 に無い層は便の表に無いので、**全頁の画素のまとめた表**
  (`full_clip_pixels_layers_merged.csv`、列の名前は同じ)から取る。v3 に在る層で、2つの表の値が同じかを印字する
- **描画色の4列**: v3 と同じ抽出側の表(`load_draw`)。そこに無い層は空のまま(測っていない)。数を印字する
- `author_*`・`why_listed` は空(頼みのとおり)。`all_masks_from_koma_vector` は全頁の表の値をそのまま使うので 0
- 末尾に1列 `pixel_source`(`stage`= v3 と同じ便の表 / `full`= 全頁の表)を足す。v3 の列はその前に同じ並びで在る

**点検**: v3 に在る層は、v3 の行と列ごとに一致するかを印字する(器具が同じであることの点検)。
**構造 DB の断面は 11-29 に替えた**(v3 は 10-26 の断面で作った)。`.clip` の層の構造の列は2つの断面で同じ(census が全表を比べた)。

**他の便の鍵にも当てる**(`--key` / `--out`、11-29 R の頼み: R2b・R4)。既定は便R2a。

出力(既定) `data/census_full/r2a_stage_role_v3_rows_20261129.csv`(非公開。`name_rule` を含むので鍵と同じ扱い)。

    ./venv/bin/python tools/census/r2a_role_v3_rows.py
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import split_units  # noqa: E402
from layer_role_table import OUT as V3, PIXCOLS, DRAWCOLS, page_order, load_draw  # noqa: E402
from p_split_columns import wd  # noqa: E402
from stage_hearing import name_rule  # noqa: E402
from stage_hearing_answers import TEXTISH  # noqa: E402
from stage_hearing_round2_b import empty_c  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
KEY = os.path.join(D, "r2a_stage_hearing_key_v2_20261128.csv")
FULL = os.path.join(D, "full_clip_pixels_layers_merged.csv")
OUT = os.path.join(D, "r2a_stage_role_v3_rows_20261129.csv")


def main(key_path: str = KEY, out_path: str = OUT) -> int:
    print(f"[役割の表 v3 と同じ列の行(Track R の依頼)] 鍵 {os.path.basename(key_path)}")
    con = db.connect()
    key = list(csv.DictReader(open(key_path, encoding="utf-8")))
    keys = [(r["page_path"], int(r["layer_id"])) for r in key]
    v3 = {(r["page_path"], int(r["layer_id"])): r for r in csv.DictReader(open(os.path.join(ROOT, V3), encoding="utf-8"))}
    head = list(next(iter(v3.values())).keys())
    full, kset = {}, set(keys)
    for r in csv.DictReader(open(FULL, encoding="utf-8")):
        k = (r["page_path"], int(r["layer_id"]))
        if k in kset:
            full[k] = r
    draw = load_draw()
    if draw is None:
        return 1
    in3 = [k for k in keys if k in v3]
    print(f"    {len(keys)}層: v3 に在る {len(in3)} / 無い {len(keys) - len(in3)} / 全頁の画素の表に在る {len(full)}")
    missing = [k for k in keys if k not in v3 and k not in full]
    if missing:
        print(f"    **画素の行がどちらにも無い層 {len(missing)}**")
        return 1

    un = split_units.units(con)
    pages = sorted({p for p, _ in keys})
    po = page_order(con, pages)
    q = ",".join("?" * len(pages))
    st = {(r[0], r[1]): r for r in con.execute(f"""
        select l.page_path, l.layer_id, coalesce(l.name, ''), k.v_layer_kind, l.layer_type, l.colour_type_index,
               l.visibility & 1, l.opacity, l.blend_mode, l.clip_raw, l.has_mask, coalesce(l.tone_enabled, false),
               p.v_canvas_px_w, p.v_canvas_px_h, p.year
          from layers l join v_layer_kind k using (page_path, layer_id) join pages p using (page_path)
         where l.page_path in ({q})""", pages).fetchall()}
    out = []
    c = collections.Counter()
    for (p, lid) in keys:
        k = (p, lid)
        s, o = st[k], po[k]
        if k in v3:
            x, src = {cn: v3[k][cn] for cn in PIXCOLS}, "stage"
            fill = int(v3[k]["all_masks_from_koma_vector"])
        else:
            x, src, fill = {cn: full[k][cn] for cn in PIXCOLS}, "full", 0
        tx = bool(TEXTISH.search(s[2]))
        empty = int(x["render_status"] == "1画素も描かれていない")
        dr = draw.get(k)
        c["描画色が在る"] += dr is not None
        vals = [p, lid, wd(p), un[wd(p)].split("\\", 2)[-1], s[14], "", "", "", "", int(tx),
                s[2], o[2], name_rule(s[2]),
                s[3], s[4], s[5], s[6], o[3], s[7], s[8], s[9], int(bool(s[10])), int(bool(s[11])), o[0], o[1],
                s[12], s[13]] + [x[cn] for cn in PIXCOLS] + [fill, empty] \
            + [(dr[cn] if dr else "") for cn in DRAWCOLS] + [empty_c(x)]
        row = dict(zip(head, vals))
        row["pixel_source"] = src
        out.append(row)
    print(f"    描画色の表に在る層 {c['描画色が在る']} / {len(keys)}(無い層は4列とも空。測っていない)")

    # 点検: v3 に在る層は v3 の行と同じか
    diff = collections.Counter()
    n_same = 0
    for row in out:
        k = (row["page_path"], row["layer_id"])
        if k not in v3:
            continue
        bad = [cn for cn in head if cn not in ("why_listed", "author_stage", "author_stage_excl_textish", "author_comment")
               and str(row[cn]) != str(v3[k][cn])]
        for cn in bad:
            diff[cn] += 1
        n_same += not bad
    print(f"    **点検: v3 に在る {len(in3)} 層のうち、全列(author_*・why_listed を除く)が v3 と一致 {n_same}**"
          + ("" if not diff else " / 違う列: " + ", ".join(f"{a} {b}" for a, b in diff.items())))
    # 点検: v3 に在る層で、便の画素の表と全頁の画素の表が同じか(v3 に無い層は全頁の表から取ったので)
    pd = collections.Counter()
    n_pf = n_pf_same = 0
    for k in in3:
        if k not in full:
            pd["全頁の表に無い"] += 1
            continue
        n_pf += 1
        bad = [cn for cn in PIXCOLS if str(v3[k][cn]) != str(full[k][cn])]
        for cn in bad:
            pd[cn] += 1
        n_pf_same += not bad
    print(f"    点検: v3 に在る層で、便の画素と全頁の画素の {len(PIXCOLS)} 列が一致 {n_pf_same} / {n_pf}"
          + ("" if not pd else " / 違う列: " + ", ".join(f"{a} {b}" for a, b in pd.items())))
    print(f"    {len(out)}層: name_rule " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["name_rule"] for r in out).most_common())
          + f" / v_layer_kind " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["v_layer_kind"] for r in out).most_common())
          + f" / empty_c=1 {sum(r['empty_c'] == '1' for r in out)}")
    # 行の番号を足す(R の聞き取りの表の row)
    for r, row in zip(key, out):
        row["row"] = r["row"]
    cols = ["row"] + head + ["pixel_source"]
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print(f"    → {out_path}({len(out)} 行、{len(cols)} 列、非公開)")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=KEY, help="鍵の表(row, page_path, layer_id を持つ)。既定は便R2a v2")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.exit(main(a.key, a.out))
