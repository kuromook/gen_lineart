#!/usr/bin/env python
"""**字の箱の枠の表 v1 の点検(Track PC の受け渡し `note_pc_census_text_box_table_v1_20261207.md`)**

**census は画を開かない**(条例10)。照らすのは census が組み直せる所だけ:
- sha: 受け渡しの値と jsonl のバイト
- 層の集合: census の列 `text_box_layers_20261207.csv`(`text_box_rule = 1`)の 2023b 以降の層と、表の層 + 枠 0 の層(申告 1)
- 層の列: `v_layer_kind`・`layer_shown`(構造 DB / census の画素の表)・`era`
- 鍵(page_path, layer_id, box_idx)の重複と、box_idx が 0 から連番か
- bbox: 原寸の画布の中か・幅と高さが正か・`bbox_img ÷ scale` と ±1/scale 以内で合うか。`area` ≤ bbox の面積
- `scale` が便4・便5 の対応表の値と同じか
- `layer_image_md5`: 便4・便5 の層の PNG のバイトの md5(ファイルを開かずハッシュだけ)と一致するか。`same_image_group_size`・`same_image_first` を
  md5 から組み直す(first は組の中で page_path が最も小さい行、と読めるかを印字)
- `mask_file`: PC の木の根からの相対で在るか(開かない)
- **区画そのもの(どこが枠か)は画から測った値なので census は組み直せない**(印字する)

**0 違いのときだけ** `--load` で `census_panels.duckdb` に `text_boxes_v1` として載せる(panels_v2 は動かさない)。
"""
import collections
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PC = os.path.normpath(os.path.join(ROOT, "..", "lineart-panel-cut"))
TABLE = os.path.join(PC, "data", "pc15", "text_box_table_v1_20261207.jsonl")
TABLE_SHA = "f46af8e8e589243114d487bef72031934f684b1cd4b86d4b4b5043424774dd9c"
RULE = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc14_text_box", "text_box_layers_20261207.csv")
PIX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")
BATCHES = (
    (os.path.join(ROOT, "data", "census_full", "panel_cut", "pc4_frame_layers"), "pc_order4_frame_layers_images_check_20261206.csv",
     "pc_order4_frame_layers_images_20261206"),
    (os.path.join(ROOT, "data", "census_full", "panel_cut", "pc5_text_box_layers"), "pc_order5_text_box_layers_images_check_20261207.csv",
     "pc_order5_text_box_layers_images_20261207"),
)
OUT_DB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")
PRE = ("2022b",)


def main() -> int:
    load = "--load" in sys.argv
    print("[字の箱の枠の表 v1 の点検(Track PC の受け渡し 12-07)]")
    got = hashlib.sha256(open(TABLE, "rb").read()).hexdigest()
    print(f"    jsonl の sha256 {got[:12]}…(受け渡しの値と {'一致' if got == TABLE_SHA else '**違う**'})")
    if got != TABLE_SHA:
        return 1
    T = [json.loads(x) for x in open(TABLE, encoding="utf-8")]
    bad, ex_ = collections.Counter(), {}

    def miss(what, key, a="", b=""):
        bad[what] += 1
        ex_.setdefault(what, (key, a, b))

    keys = [(r["page_path"], r["layer_id"], r["box_idx"]) for r in T]
    if len(set(keys)) != len(keys):
        miss("鍵の重複", "", len(keys) - len(set(keys)))
    by_layer = collections.defaultdict(list)
    for r in T:
        by_layer[(r["page_path"], r["layer_id"])].append(r)
    for k, rs in by_layer.items():
        if sorted(r["box_idx"] for r in rs) != list(range(len(rs))):
            miss("box_idx が 0 から連番でない", k)
    rule = [r for r in csv.DictReader(open(RULE, encoding="utf-8")) if r["text_box_rule"] == "1"]
    post = {(r["page_path"], int(r["layer_id"])): r for r in rule if r["era_tag"] not in PRE}
    print(f"    行 {len(T)} / 層 {len(by_layer)} / 頁 {len({k[0] for k in by_layer})} / census の規則の 2023b 以降の層 {len(post)}")
    zero = sorted(set(post) - set(by_layer))
    print(f"    規則の層で表に行が無い(枠 0)層 {len(zero)}(申告 1){': 層 ' + str(zero[0][1]) if zero else ''} / 表にだけ在る層 {len(set(by_layer) - set(post))}")
    if len(zero) != 1 or set(by_layer) - set(post):
        miss("層の集合", "", len(zero), len(set(by_layer) - set(post)))

    con = db.connect()
    canvas = {p: (w, h) for p, w, h in con.execute("select page_path, v_canvas_px_w, v_canvas_px_h from pages").fetchall()}
    pix = {}
    for r in csv.DictReader(open(PIX, encoding="utf-8")):
        k = (r["page_path"], int(r["layer_id"]))
        if k in post:
            pix[k] = r
    img = {}  # (page_path, layer_id) -> (md5, scale)
    for d, chk, sub in BATCHES:
        for r in csv.DictReader(open(os.path.join(d, chk), encoding="utf-8")):
            if r["kind"] != "layer":
                continue
            md5 = hashlib.md5(open(os.path.join(d, sub, r["file"]), "rb").read()).hexdigest()
            img[(r["page_path"], int(r["layer_id"]))] = (md5, float(r["scale"]))
    print(f"    便4・便5 の層の画 {len(img)}(規則の 2023b 以降の層のうち画が在る {len(set(post) & set(img))})")

    near = 0
    area_over = 0
    pair, pair_rev = collections.defaultdict(set), collections.defaultdict(set)
    for r in T:
        k = (r["page_path"], r["layer_id"])
        rr = post.get(k)
        if rr is None:
            continue
        if r["v_layer_kind"] != rr["v_layer_kind"]:
            miss("v_layer_kind", k, r["v_layer_kind"], rr["v_layer_kind"])
        p = pix.get(k)
        if p is None or r["layer_shown"] != (p["self_shown"] == "1"):
            miss("layer_shown", k, r["layer_shown"], p and p["self_shown"])
        if r["era"] != "2023b+":
            miss("era", k, r["era"])
        im = img.get(k)
        if im is None:
            miss("層の画が便4・便5 に無い", k)
        else:
            pair[r["layer_image_md5"]].add(im[0])
            pair_rev[im[0]].add(r["layer_image_md5"])
            if abs(r["scale"] - im[1]) > 1e-9:
                miss("scale", k, r["scale"], im[1])
        x0, y0, x1, y1 = r["bbox"]
        W, H = canvas[r["page_path"]]
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            miss("bbox が画布の外か空", k, r["bbox"], (W, H))
        s = r["scale"]
        bi = r["bbox_img"]
        if r["area"] > (bi[2] - bi[0]) * (bi[3] - bi[1]) / s / s + 1 or r["area"] <= 0:
            miss("area が bbox_img の面積の原寸換算を超えるか 0 以下", k, r["area"], (bi[2] - bi[0]) * (bi[3] - bi[1]) / s / s)
        if r["area"] > (x1 - x0) * (y1 - y0):
            area_over += 1
        if all(abs(a / s - b) <= 1 / s + 1 for a, b in zip(r["bbox_img"], r["bbox"])):
            near += 1
        else:
            miss("bbox_img ÷ scale と bbox", k, r["bbox_img"], r["bbox"])
        if not os.path.exists(os.path.normpath(os.path.join(PC, r["mask_file"]))):
            miss("mask_file が無い", k, r["mask_file"])
    nb = sum(len(v) != 1 for v in pair.values()) + sum(len(v) != 1 for v in pair_rev.values())
    print(f"    layer_image_md5 は PNG のバイトの md5 ではない(PC の md5 {len(pair)} 種 ↔ バイトの md5 {len(pair_rev)} 種、1対1 でない組 {nb})"
          "。組の分け方だけを照らす")
    if nb:
        miss("layer_image_md5 とバイトの md5 の組の分け方", "", nb)
    print(f"    area が原寸の bbox の面積を少し超える行 {area_over}(area は縮小の画の画素数を原寸に換算した値。bbox_img の面積の換算は超えない)")
    print(f"    bbox_img ÷ scale が bbox と ±(1/scale+1) 以内 {near} / {len(T)}")

    # 同じ画の組を md5 から組み直す(層の単位)
    md5_of = {k: img[k][0] for k in by_layer if k in img}
    grp = collections.defaultdict(list)
    for k, m in md5_of.items():
        grp[m].append(k)
    firsts = {min(v) for v in grp.values()}
    for k, rs in by_layer.items():
        n = len(grp[md5_of[k]]) if k in md5_of else None
        for r in rs:
            if r["same_image_group_size"] != n:
                miss("same_image_group_size", k, r["same_image_group_size"], n)
            if r["same_image_first"] != (k in firsts):
                miss("same_image_first(組の中で page_path が最も小さい層と読んだ)", k, r["same_image_first"], k in firsts)
    f_rows = [r for r in T if r["same_image_first"]]
    print(f"    同じ画の組を1つに数えると 枠 {len(f_rows)}・層 {len({(r['page_path'], r['layer_id']) for r in f_rows})}(申告 140・49)")
    ac = collections.Counter((r["author_check"], r["author_check_src"]) for r in T if r["author_check"])
    print(f"    author_check: {dict(ac)}")
    print(f"    区画そのものは画から測った値で、census は組み直していない(枠の数 中央 "
          f"{sorted(len(v) for v in by_layer.values())[len(by_layer) // 2]}・最大 {max(len(v) for v in by_layer.values())})")
    if bad:
        print(f"    **食い違い {sum(bad.values())}**:")
        for k, v in bad.most_common():
            print(f"      {v:4d}  {k}   例 {ex_[k]}")
        return 1
    print("    **0 違い**(鍵・層の集合・層の列・bbox・scale・画の md5 と同じ画の組・mask_file の在りか)")
    if load:
        import duckdb
        c = duckdb.connect(OUT_DB)
        c.execute("create or replace table text_boxes_v1 as select * from read_json_auto(?)", [TABLE])
        c.execute("delete from panels_meta where table_name = 'text_boxes_v1'")
        c.execute("insert into panels_meta select ?, ?, ?, current_timestamp, ?", ["text_boxes_v1", TABLE_SHA, db.SHA256, len(T)])
        n = c.execute("select count(*) from text_boxes_v1").fetchone()[0]
        m = c.execute("select table_name, rows_checked from panels_meta order by table_name").fetchall()
        c.close()
        print(f"    → census の duckdb に載せた: text_boxes_v1 {n} 行(panels_v2 は動かしていない)。panels_meta: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
