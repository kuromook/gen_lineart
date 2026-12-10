"""Q41 下見: 作者の札のある名前 effect の層(Q31〜Q34・Q40 の画)× その頁のコマ。届いた層の画を PC のコマのマスクで切り、
コマの中の墨(灰にして < 245)の画素を数える。コマ = mask_file の bbox の中の最大の連結成分(追補1)(聞き取りの表を作るための選別。census の列ではない)。
出力 data/q41/q41_population_20261210.csv、落とした数は理由別に印字(規律9)。"""
import json, csv, collections, os, duckdb, numpy as np, cv2
os.makedirs("data/q41", exist_ok=True)
H = ["q31_hearing", "q32_hearing", "q33_hearing_b1", "q33_hearing_b2", "q34_hearing", "q40_hearing"]
lab = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/census/q40_labels_20261210/q_effect_author_labels_v3_20261210.csv")) if r["label_source"] == "作者"}
c = duckdb.connect("../census_db/census_panels.duckdb", read_only=True)
PC = "../lineart-panel-cut/"
drop = collections.Counter(); out = []; seen = set()
for h in H:
    for r in json.load(open(f"data/frames/{h}/arm_log.json")):
        k = (r["page_path"], str(r["layer_id"]))
        if k in seen: drop["層: 二つの便に出た(先の便を使う)"] += 1; continue
        seen.add(k)
        if k not in lab: drop["層: 作者の札が無い"] += 1; continue
        img = f"data/frames/{h}/img/{r['id']}_layer.png"
        L = cv2.imread(img, cv2.IMREAD_GRAYSCALE); ink = L < 245
        P = c.execute("select comp_idx, layer_id, mask_file, excluded, full_canvas, bbox, area, connectivity from panels_v2 where page_path=?", [r["page_path"]]).fetchall()
        if not P: drop["層: 頁にコマが無い"] += 1; continue
        for comp, pl, mf, ex, fc, bb, area, conn in P:
            if ex: drop[f"コマ: excluded={ex}"] += 1; continue
            if fc: drop["コマ: 全面"] += 1; continue
            M = cv2.imread(PC + mf, cv2.IMREAD_GRAYSCALE)
            if abs(M.shape[1] / M.shape[0] - L.shape[1] / L.shape[0]) > .01: drop["コマ: マスクと画の縦横比が違う"] += 1; continue
            # mask_file はコマ枠の層の全コマ。行のコマ = bbox の中で最も大きい連結成分(原寸で取ってから縮める)
            x0, y0, x1, y1 = bb; sub = (M[y0:y1 + 1, x0:x1 + 1] >= 128).astype(np.uint8)
            n, lab_, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8 if conn == 8 else 4)
            if n < 2: drop["コマ: bbox の中にマスクが無い"] += 1; continue
            j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if abs(int(st[j, cv2.CC_STAT_AREA]) - area) > .01 * area: drop["コマ: 連結成分の面積が表と違う"] += 1; continue
            full = np.zeros(M.shape, np.uint8); full[y0:y1 + 1, x0:x1 + 1] = (lab_ == j) * 255
            m = cv2.resize(full, (L.shape[1], L.shape[0]), interpolation=cv2.INTER_AREA) >= 128
            n_in = int((ink & m).sum()); n_all = int(ink.sum())
            out.append(dict(page_path=r["page_path"], layer_id=k[1], hearing=h, item=r["id"], layer_img=img, panel_layer_id=pl, comp_idx=comp, mask_file=mf,
                            panel_px=int(m.sum()), bbox=json.dumps(bb), ink_in=n_in, ink_layer=n_all, ink_frac_of_layer=round(n_in / max(n_all, 1), 4),
                            layer_label=lab[k]["author_class_v2"], year_label=r["year_label"], work=r["page_path"].split("\\")[3]))
with open("data/q41/q41_population_20261210.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print("落とした:", dict(drop))
print("層×コマ", len(out), "層", len({(o['page_path'], o['layer_id']) for o in out}))
for t in (0, 50, 200, 1000):
    R = [o for o in out if o["ink_in"] > t]
    print(f"墨 > {t}: 層×コマ {len(R)} 層 {len({(o['page_path'], o['layer_id']) for o in R})}", dict(collections.Counter(o["layer_label"] for o in R)))
R = [o for o in out if o["ink_in"] > 200]
pl = collections.Counter((o["page_path"], o["layer_id"]) for o in R)
print("墨 > 200 のコマの数/層:", dict(collections.Counter(pl.values())))
