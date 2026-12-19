#!/usr/bin/env python
"""**R4p 第4便の面の列(panel-cut、12-18)を census に載せる前の照合**(ユーザー 2026-12-19「OK」)。

照らすもの: sha(PC の返事の値)/ 60行・id 重複 0 / 鍵(page_path, layer_id, panel_layer_id, panel_comp_idx, comp_idx)が
census の面の表 r4p 版に在り、area・era・work・fill_kind が同じ / pc_page_id が R4p の画の便の頁 /
列の範囲(fringe 系は 0〜1、空欄の数を列ごとに印字)/ page_has_no_frame_in_page_image = 1 の面の数。
数は PC の器具が出したもの(census は画を開かず、形と鍵の整合だけを見る)。

    ./venv/bin/python tools/census/r4p_batch4_columns_check_20261219.py <列.csv>
"""
import collections, csv, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FACES = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc17_faces_r4p", "face_table_r4p_20261217.jsonl")
ORDER = os.path.join(ROOT, "outbox", "pc_order4_r4p_layers_images_order_20261216.csv")
SHA = "2297bfb894cc1b46b6f3f664162c34a5158390ec25cc80c5a56c9bd3e7235a95"
KEY = ("page_path", "layer_id", "panel_layer_id", "panel_comp_idx", "comp_idx")


def main() -> int:
    src = sys.argv[1]
    bad = collections.Counter()
    h = hashlib.sha256(open(src, "rb").read()).hexdigest()
    print(f"[R4p 第4便の面の列] sha256 {h[:16]}…(PC の返事の値と{'同じ' if h == SHA else '違う'})")
    bad["sha が違う"] += h != SHA
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    print(f"    行 {len(rows)} / 列 {len(rows[0])}")
    bad["60行でない"] += len(rows) != 60
    bad["id の重複"] += len(rows) - len({r["id"] for r in rows})
    want = {tuple(str(r[k]) for k in KEY) for r in rows}
    faces = {}
    for line in open(FACES, encoding="utf-8"):
        f = json.loads(line)
        k = tuple(str(f[k]) for k in KEY)
        if k in want:
            faces[k] = f
    opages = {r["page_path"] for r in csv.DictReader(open(ORDER, encoding="utf-8"))}
    for r in rows:
        k = tuple(str(r[x]) for x in KEY)
        f = faces.get(k)
        if f is None:
            bad["鍵が面の表 r4p 版に無い"] += 1
            continue
        for c in ("area", "era", "work", "fill_kind"):
            bad[f"{c} が面の表と違う"] += str(f[c]) != r[c]
        bad["頁が R4p の画の便に無い"] += r["page_path"] not in opages
    blank = {c: sum(r[c] == "" for r in rows) for c in rows[0]}
    print("    空欄のある列: " + (" / ".join(f"{c} {n}" for c, n in blank.items() if n) or "なし"))
    for c in ("fringe", "fringe_small_64", "fringe_small_256", "fringe_small_1024", "fringe_small_4096", "cover_v2_3d_r3"):
        v = [float(r[c]) for r in rows if r[c] != ""]
        bad[f"{c} が 0〜1 の外"] += sum(not 0 <= x <= 1 for x in v)
        print(f"    {c}: 値 {len(v)} / 最小 {min(v):.4f} / 中央 {sorted(v)[len(v)//2]:.4f} / 最大 {max(v):.4f}")
    bad["fringe_small_4096 > fringe"] += sum(float(r["fringe_small_4096"]) > float(r["fringe"]) + 1e-9
                                             for r in rows if r["fringe"] and r["fringe_small_4096"])
    cnt = lambda c: " / ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r[c] for r in rows).items()))
    for c in ("era", "fill_kind", "author_page", "page_has_no_frame_in_page_image"):
        print(f"    {c}: {cnt(c)}")
    nl = [len(r["line_layers_v2"].split()) for r in rows]
    print(f"    line_layers_v2(線 L の層の id の並び)の層の数: 最小 {min(nl)} / 最大 {max(nl)} / 0 層の面 {nl.count(0)}")
    # PC の返事: `_3d` の足しは 0 面、`_3d` 版は v2 と同じ値。line_layers_3d・changes の空欄は「足した層が無い」の意味
    bad["line_layers_3d に値が在る(PC は足し 0 面と書いた)"] += sum(r["line_layers_3d"] != "" for r in rows)
    bad["ring_comp_area の空欄が n_ring_comps 0 と揃わない"] += sum((r["ring_comp_area_median"] == "") != (r["n_ring_comps"] == "0") for r in rows)
    bad["changes に値が在る"] += sum(r["changes"] != "" for r in rows)
    bad["cover の空欄(PC は 0 と書いた)"] += sum(r["cover_v2_3d_r3"] == "" for r in rows)
    tot = sum(bad.values())
    for k, v in bad.items():
        if v:
            print(f"    違い: {k} {v}")
    print(f"  食い違い {tot}")
    return 1 if tot else 0


if __name__ == "__main__":
    sys.exit(main())
