#!/usr/bin/env python
"""**コマの表 v1 の組み直し: panel-cut の表を、画を開かずに別の材料から組み直して照らす**(Track PC の受け渡し
`note_pc_census_panel_table_v1_20261204.md`。ユーザー 12-03「census の別ファイルでリンク」)。

**census は画を開かない**(条例10)。塊は別の材料から組み直す:
- `folder_mask`: 構造 DB `koma_frames.components_offset`(抽出側が数えた塊の bbox・area。8 近傍・>= 128)
- `vector_polygon`: 層ごとの計だけ(塊の数・面積)。点検の表(便1)の `n_components_png`・`area_png` と、抽出側の器具の表
  `koma_rebuild_*_20261029.csv` の polygon の行(`_offset4_` を優先)。**塊ごとの bbox は独立の材料が無く照らせない**(印字する)
- `mask_sha256`: 納品の sha256 の控え(便1・便1b)。手元の ako6・ako7 は census がファイルのバイトの sha256 を取る(画として読まない)
- `hidden`: 構造 DB の `visibility & 1` が 0 の層が自分か祖先に在る
- `excluded`: 上から最初に当たったもの。hidden / mosaic(`koma_frames.name` に「モザイク」)/
  monologue_under_text(祖先のフォルダーの名前が大小無視で `text` に完全一致)
- `era`: 年代札が `2023b` 以上(札の文字の順)。`full_canvas`: bbox = 画布(`v_canvas_px_w/h`)

照らすのは鍵(page_path, layer_id, comp_idx)ごとの全列。食い違いは列ごとに数えて印字する(規律9)。
**0 違いのときだけ** `--load` で census の duckdb(構造 DB の隣、作業木の外)に載せる。構造 DB には書かない。
"""
import collections
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
PC = os.path.join(ROOT, "..", "lineart-panel-cut")
TABLE = os.path.join(PC, "data", "pc3", "panel_table_v1_20261204.jsonl")
TABLE_SHA = "4c23d56e029a1cc986512df8f173ea84c0b0e9b52907005a4e7550d0f4511b05"
C1 = os.path.join(D, "panel_cut", "pc1_koma_masks")
C1B = os.path.join(D, "panel_cut", "pc1b_stale34")
CHECK1 = os.path.join(C1, "pc_order1_koma_masks_check_20261203.csv")
SHA1 = os.path.join(C1, "pc_order1_koma_masks_20261203.sha256")
SHA1B = os.path.join(C1B, "pc_order1b_stale34_20261204.sha256")
KR = [os.path.join(ROOT, "inbox", "koma_rebuild_offset4_20261029.csv"), os.path.join(ROOT, "inbox", "koma_rebuild_20261029.csv")]
OUT_DB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")


def sha_list(path):
    out = {}
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\r\n")
        if ln:
            h, f = ln.split(None, 1)
            out[os.path.basename(f.lstrip("*").replace("\\", "/"))] = h
    return out


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    load = "--load" in sys.argv
    print("[コマの表 v1 の組み直し(Track PC の受け渡し)]")
    got = file_sha(TABLE)
    print(f"    PC の表 sha256 {'一致' if got == TABLE_SHA else '**違う** ' + got[:16]}")
    if got != TABLE_SHA:
        return 1
    T = [json.loads(ln) for ln in open(TABLE, encoding="utf-8")]
    print(f"    PC の表 {len(T):,} 行")
    c = db.connect()
    pages = {p: dict(year=y, work=w, cw=cw, ch=ch) for p, y, w, cw, ch in c.execute(
        "select page_path, year, work, v_canvas_px_w, v_canvas_px_h from pages").fetchall()}
    LY = collections.defaultdict(dict)
    for p, i, n, vis, par, fo in c.execute(
            "select page_path, layer_id, coalesce(name, ''), visibility, parent_id, folder from layers").fetchall():
        LY[p][i] = dict(name=n, vis=(vis or 0) & 1, parent=par, folder=bool(fo))
    kind = {(p, i): k for p, i, k in c.execute("select page_path, layer_id, v_layer_kind from v_layer_kind").fetchall()}
    KF = {(p, i): dict(name=n or "", err=e, comps=json.loads(co) if co else None)
          for p, i, n, e, co in c.execute("select page_path, layer_id, name, error, components_offset from koma_frames").fetchall()}
    ex = exclusions.load()

    def anc(p, i):
        out, q = [], LY[p][i]["parent"]
        while q in LY[p]:
            out.append(LY[p][q]); q = LY[p][q]["parent"]
        return out

    # --- 組み直し ---
    sh = sha_list(SHA1); sh.update(sha_list(SHA1B))
    chk = list(csv.DictReader(open(CHECK1, encoding="utf-8")))
    vec = {(r["page_path"], int(r["layer_id"])): r for r in chk
           if r["kind"].endswith("vector_polygon") and r["state"] == "写した"}
    kr = {}
    for f in KR:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if r["method"] == "polygon":
                kr.setdefault((r["page_path"], int(r["layer_id"])), r)
    drop = collections.Counter()
    rebuilt = {}       # 鍵 -> 列(folder_mask)
    layer_tot = {}     # (p, i) -> (how, n, area)
    for (p, i), k in KF.items():
        if p in ex:
            drop["恒久除外の頁"] += 1; continue
        if kind.get((p, i)) != "frame_folder":
            drop["frame_folder でない"] += 1; continue
        if (p, i) in vec:
            v = vec[(p, i)]
            layer_tot[(p, i)] = ("vector_polygon", int(v["n_components_png"]), int(v["area_png"]))
            continue
        if k["err"]:
            drop["マスクが読めず、ベクターの画も無い"] += 1; continue
        if not k["comps"]:
            drop["塊 0"] += 1; continue
        cs = sorted(k["comps"], key=lambda d: (d["bbox"][1], d["bbox"][0]))
        layer_tot[(p, i)] = ("folder_mask", len(cs), sum(d["area"] for d in cs))
        for j, d in enumerate(cs):
            rebuilt[(p, i, j)] = dict(bbox=list(d["bbox"]), area=d["area"])
    print(f"    組み直した層: folder_mask {sum(v[0] == 'folder_mask' for v in layer_tot.values()):,} / vector_polygon "
          f"{sum(v[0] == 'vector_polygon' for v in layer_tot.values()):,}(落とした: " + " / ".join(f"{a} {b}" for a, b in sorted(drop.items())) + ")")

    # --- 照らす ---
    bad = collections.Counter()
    ex_ = collections.defaultdict(list)

    def miss(col, key, a, b):
        bad[col] += 1
        if len(ex_[col]) < 3:
            ex_[col].append((key[0][-40:], key[1], key[2] if len(key) > 2 else "", a, b))

    Tk = {(r["page_path"], r["layer_id"], r["comp_idx"]): r for r in T}
    assert len(Tk) == len(T), "鍵が重なる"
    t_layers = collections.defaultdict(list)
    for r in T:
        t_layers[(r["page_path"], r["layer_id"])].append(r)
    for L in set(t_layers) - set(layer_tot):
        miss("層: PC に在って組み直しに無い", L, "", "")
    for L in set(layer_tot) - set(t_layers):
        miss("層: 組み直しに在って PC に無い", L, layer_tot[L], "")
    lsha = {}
    odd_root = set()
    vec_bbox_unchecked = 0
    for L, rs in t_layers.items():
        if L not in layer_tot:
            continue
        p, i = L
        how, n, area = layer_tot[L]
        if sorted(r["comp_idx"] for r in rs) != list(range(len(rs))):
            miss("comp_idx が 0 から続かない", L, "", "")
        if {r["how"] for r in rs} != {how}:
            miss("how", L, how, {r["how"] for r in rs})
        if len(rs) != n:
            miss("層の塊の数", L, n, len(rs))
        if sum(r["area"] for r in rs) != area:
            miss("層の面積の計", L, area, sum(r["area"] for r in rs))
        a_ = anc(p, i)
        hid = LY[p][i]["vis"] == 0 or any(x["vis"] == 0 for x in a_)
        mosaic = "モザイク" in KF[L]["name"]
        mono = any(x["folder"] and x["name"].strip().casefold() == "text" for x in a_)
        exc = "hidden" if hid else "mosaic" if mosaic else "monologue_under_text" if mono else None
        era = "2023b+" if str(pages[p]["year"]) >= "2023b" else "pre2023b"
        for r in rs:
            key = (p, i, r["comp_idx"])
            if how == "folder_mask":
                b = rebuilt.get(key)
                if b is None:
                    miss("塊が組み直しに無い", key, "", ""); continue
                if r["bbox"] != b["bbox"]:
                    miss("bbox", key, b["bbox"], r["bbox"])
                if r["area"] != b["area"]:
                    miss("area", key, b["area"], r["area"])
            else:
                vec_bbox_unchecked += 1
            for col, want in (("hidden", hid), ("excluded", exc), ("kname", KF[L]["name"]), ("work", pages[p]["work"]),
                              ("era", era), ("connectivity", 8),
                              ("full_canvas", r["bbox"] == [0, 0, pages[p]["cw"], pages[p]["ch"]])):
                if r[col] != want:
                    miss(col, key, want, r[col])
            mf = r["mask_file"]
            base = os.path.basename(mf)
            if base in sh:
                want_sha = sh[base]
            else:
                fp = os.path.normpath(os.path.join(PC, mf))
                if not os.path.exists(fp) and os.path.exists(os.path.normpath(os.path.join(PC, "..", mf))):
                    fp = os.path.normpath(os.path.join(PC, "..", mf))
                    odd_root.add(mf)
                if fp not in lsha:
                    lsha[fp] = file_sha(fp) if os.path.exists(fp) else "ファイルが無い"
                want_sha = lsha[fp]
            if r["mask_sha256"] != want_sha:
                miss("mask_sha256", key, want_sha[:12], r["mask_sha256"][:12])
        if how == "vector_polygon" and L in kr and (int(kr[L]["n_components"]), int(kr[L]["area"])) != (n, area):
            miss("ベクター: 点検の表と器具の表(polygon)が違う", L, (n, area), (kr[L]["n_components"], kr[L]["area"]))
    print(f"    sha を census がバイトから取った手元のファイル {len(lsha)}(納品の控えに無いもの)。"
          f"うち `mask_file` が PC の木の根でなく、その1つ上からの相対だったもの {len(odd_root)}")
    print(f"    vector_polygon の塊 {vec_bbox_unchecked:,} 行は bbox を照らせない(層の塊の数と面積の計だけ照らした)")
    exc_n = collections.Counter(str(r["excluded"]) for r in T)
    print("    PC の excluded: " + " / ".join(f"{a} {b:,}" for a, b in exc_n.most_common()))
    if bad:
        print(f"    **食い違い {sum(bad.values()):,}**(列ごと):")
        for k, v in bad.most_common():
            print(f"      {v:6,}  {k}   例 {ex_[k]}")
        return 1
    print("    **0 違い**(照らした列: 層の集合・how・塊の数・面積の計・folder_mask の塊ごとの bbox と area・hidden・excluded・"
          "kname・work・era・connectivity・full_canvas・mask_sha256)")
    if load:
        import duckdb
        con = duckdb.connect(OUT_DB)
        con.execute("create or replace table panels_v1 as select * from read_json_auto(?)", [TABLE])
        con.execute("create or replace table panels_meta as select ? as table_name, ? as source_sha256, ? as structure_db_sha256, "
                    "current_timestamp as loaded_at, ? as rows_checked", ["panels_v1", TABLE_SHA, db.SHA256, len(T)])
        n = con.execute("select count(*) from panels_v1").fetchone()[0]
        con.close()
        print(f"    → census の duckdb に載せた: panels_v1 {n:,} 行(作業木の外、構造 DB の隣)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
