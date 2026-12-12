"""R4d の縁の列 2つを面の表 v1 の面に引く(R の発注 note_pc_r4d_edge_columns_order_20261212、R の登録 prereg_r4d_brush_edge_20261212)。
使い方: pc17d_edge_columns.py <出力.csv> <面の一覧.csv> [<面の一覧.csv> ...]
定義(R が先に決めたもの。動かさない。原寸の画素、コマの塊 K の中だけで数える):
  edge_soft = |{p in R2 : 1 <= v(p) <= 127}| / |R2|、R2 = (F を 3x3 で 2回ふくらませた) - F、∩ K
  fringe    = |{p in R8 : v(p) >= 128 かつ F と 8連結でつながっていない}| / |R8|、R8 = 8回、∩ K
  v = 同じ層の 8bit 値(マスクの灰。トーン・ベタの層だけ。墨の塗りの層は来たら止まる)
  「8連結でつながっていない」は K の中の v>=128 の連結成分で見る。F 自身が K の中の v>=128 の成分なので、
  R8 の v>=128 の画素は作りの上で全部 F の外の成分になる —— その数を印字して確かめる(fringe_check)。
面は pc17_face_crops.py と同じ手順で引き直し、面積が一覧と違えば止まる。
"""
import sys, os, csv, collections
import numpy as np, cv2, duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc16_faces as P  # noqa

K3 = np.ones((3, 3), np.uint8)


def main(out, lists):
    faces = []
    for lf in lists:
        for f in csv.DictReader(open(lf, encoding="utf-8")):
            f["_list"] = os.path.basename(lf); faces.append(f)
    ids = [f["id"] for f in faces]; assert len(ids) == len(set(ids)), "id の重複"
    rows = list(csv.DictReader(open(P.CHK, encoding="utf-8-sig")))
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(P.ROOT, "../census_db/census_panels.duckdb"))
    by_page = collections.defaultdict(list)
    for f in faces: by_page[f["pc_page_id"]].append(f)
    res = {}
    for pid in sorted(by_page):
        mine = [r for r in rows if r["page_id"] == pid]
        page = [r for r in mine if r["kind"] == "page"][0]
        Pn = {k[:2]: v for k, v in P.panels_of(c, page["page_path"], collections.Counter())}
        for f in by_page[pid]:
            lr = [r for r in mine if r["kind"] in P.KIND and r["layer_id"] == f["layer_id"]][0]
            assert lr["kind"] in ("fill_mask", "tone_mask"), (f["id"], lr["kind"])
            V = cv2.imread(os.path.join(P.IMG, lr["file"]), 0)
            M = V >= 128
            assert (M == P._read_fill(os.path.join(P.IMG, lr["file"]), lr["kind"])).all()
            y0, y1, x0, x1, Kc = Pn[(int(f["panel_layer_id"]), int(f["panel_comp_idx"]))]
            _n, cl = cv2.connectedComponents((M[y0:y1, x0:x1] & Kc).astype(np.uint8), connectivity=8)
            F = cl == int(f["comp_idx"])
            assert int(F.sum()) == int(f["area"]), (f["id"], int(F.sum()), f["area"])
            v = V[y0:y1, x0:x1]
            # 塊の窓の外へふくらむ分は K の外なので数えない。窓の縁で切れないよう 8 画素足して膨らませる
            Fp = np.pad(F, 8).astype(np.uint8)
            D2 = cv2.dilate(Fp, K3, iterations=2)[8:-8, 8:-8].astype(bool)
            D8 = cv2.dilate(Fp, K3, iterations=8)[8:-8, 8:-8].astype(bool)
            Rg2a, Rg8a = D2 & ~F, D8 & ~F
            Rg2, Rg8 = Rg2a & Kc, Rg8a & Kc
            soft = (v >= 1) & (v <= 127)
            hi_other = (v >= 128) & Kc & (cl != int(f["comp_idx"]))
            n2, n8 = int(Rg2.sum()), int(Rg8.sum())
            k2 = int((Rg2 & soft).sum()); k8 = int((Rg8 & hi_other).sum())
            k8_all = int((Rg8 & (v >= 128)).sum())
            # 窓の外(塊の外の画布)にはみ出した輪も数えて印字する(数えないものを数える。規律9)
            out2 = int(Rg2a.sum()) - n2; out8 = int(Rg8a.sum()) - n8
            res[f["id"]] = dict(id=f["id"], list=f["_list"], pc_page_id=pid, layer_id=f["layer_id"],
                panel_layer_id=f["panel_layer_id"], panel_comp_idx=f["panel_comp_idx"], comp_idx=f["comp_idx"],
                area=f["area"], edge_soft=(k2 / n2 if n2 else ""), fringe=(k8 / n8 if n8 else ""),
                ring2_px=n2, ring8_px=n8, ring2_soft_px=k2, ring8_fringe_px=k8,
                ring2_outside_panel_px=out2, ring8_outside_panel_px=out8, fringe_check_ge128_px=k8_all)
            print(f["id"], pid, "面積", f["area"], "R2", n2, "soft", k2, "R8", n8, "fringe", k8, "(>=128 全部", k8_all, ")", flush=True)
            del V, M
    keys = list(next(iter(res.values())).keys())
    with open(out, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, keys); w.writeheader()
        for i in ids: w.writerow(res[i])
    print("行", len(res), "/ 一覧", len(ids))
    print("輪の画素 0 の面: R2", sum(r["ring2_px"] == 0 for r in res.values()), "R8", sum(r["ring8_px"] == 0 for r in res.values()))
    print("fringe の画素 ≠ 輪の >=128 全部 の面:", sum(r["ring8_fringe_px"] != r["fringe_check_ge128_px"] for r in res.values()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
