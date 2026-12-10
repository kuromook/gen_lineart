"""PC16 面の表 v1(census へ渡す)。走行の出力に、how・器具・作者の目視の答え・中身が同じ組の印を足す。行は消さない。
面は (page_path, layer_id, panel_layer_id, panel_comp_idx, comp_idx) で一意。マスクは書かない(56万面)—— 便3 の層の画と
panels_v2 のマスクから faces_in_panels(pc16_faces.py)で引き直せる。
"""
import os, json, csv, hashlib, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data/pc16/pc16_faces_20261208.jsonl")
OUT = os.path.join(ROOT, "data/pc16/face_table_v1_20261210.jsonl")
SAME = {"pc3f_07": ("pc16_mars_page0016", "newer (kept in sampling)"), "pc3f_11": ("pc16_mars_page0016", "older (excluded from sampling, addendum 2)")}
INSTRUMENT = "pc16_faces v1 (faces_in_panels: fill layer mask>=128 / ink alpha>=128 & gray<128, x panels_v2 mask, 8-conn; no area floor)"


def main():
    lst = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data/pc16/check/pc16_check_list.csv")))}
    ans = {}
    for l in open(os.path.join(ROOT, "data/pc16/pc16_answers.jsonl")):
        r = json.loads(l); ans[r["item_id"]] = r  # 最後の行が最新
    chk = {}
    for qid, x in lst.items():
        a = ans[qid]
        chk[(x["page_id"], int(x["layer"]), int(x["koma"]), int(x["comp"]))] = (qid, a["value"], (a.get("comment") or "").strip())
    n = collections.Counter()
    with open(OUT, "w") as fo:
        for l in open(SRC):
            f = json.loads(l)
            k = (f["page_id"], f["layer"], f["koma"], f["comp"])
            c = chk.get(k)
            g = SAME.get(f["page_id"])
            row = {"page_path": f["page_path"], "layer_id": f["layer"], "panel_layer_id": f["panel_layer_id"], "panel_comp_idx": f["panel_comp_idx"],
                   "comp_idx": f["comp"], "how": "panel_x_fill_layer", "fill_kind": f["kind"], "era": f["era"], "work": f["work"],
                   "panel_how": f["panel_how"], "area": f["area"], "bbox": f["bbox"], "panel_box_yyxx": f["box"],
                   "touches_panel_edge": f["touches_panel_edge"], "in_line": f["in_line"], "support": f["support"], "leak": f["leak"],
                   "island_n_panels": f["island_n_panels"], "island_outside_panels_px": f["island_outside_panels_px"],
                   "pc_page_id": f["page_id"], "same_content_group": g[0] if g else None, "same_content_role": g[1] if g else None,
                   "author_check_id": c[0] if c else None, "author_check": c[1] if c else None, "author_check_comment": c[2] if c else None,
                   "instrument": INSTRUMENT}
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            n["rows"] += 1; n["author_checked"] += bool(c)
    assert n["author_checked"] == 20, n
    sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(os.path.join(ROOT, "data/pc16/SHA256SUMS"), "w").write(f"{sha}  face_table_v1_20261210.jsonl\n")
    print(dict(n), "→", OUT, sha)


if __name__ == "__main__":
    main()
