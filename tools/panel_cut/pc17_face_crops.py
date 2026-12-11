"""面の表 v1 の行から、PC16 の作者の目視と同じ3枚(原寸の面・原寸の層だけ・頁の縮小)を作る。
使い方: pc17_face_crops.py <面の一覧.csv(id, pc_page_id, layer_id, panel_layer_id, panel_comp_idx, comp_idx, area, bbox)> <出力フォルダー>
絵の描き方は pc16_author_check.py と同じ(色・余白・縁の太さ)。面は表 v1 の器具で引き直し、面積が一致しなければ止まる。
"""
import sys, os, csv, json, hashlib, collections
import numpy as np, cv2, duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc16_faces as P  # noqa
from pc16_author_check import line_of, outline, PAD  # noqa


def main(listfile, outdir):
    os.makedirs(outdir, exist_ok=True)
    faces = list(csv.DictReader(open(listfile, encoding="utf-8")))
    rows = list(csv.DictReader(open(P.CHK, encoding="utf-8-sig")))
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(P.ROOT, "../census_db/census_panels.duckdb"))
    by_page = collections.defaultdict(list)
    for f in faces: by_page[f["pc_page_id"]].append(f)
    for pid in sorted(by_page):
        mine = [r for r in rows if r["page_id"] == pid]
        page = [r for r in mine if r["kind"] == "page"][0]
        line = line_of(mine)
        Pn = {k[:2]: v for k, v in P.panels_of(c, page["page_path"], collections.Counter())}
        comp_img = cv2.imread(os.path.join(P.IMG, page["file"]))
        s = float(page["scale"])
        for f in by_page[pid]:
            lr = [r for r in mine if r["kind"] in P.KIND and r["layer_id"] == f["layer_id"]][0]
            M = P._read_fill(os.path.join(P.IMG, lr["file"]), lr["kind"])
            y0, y1, x0, x1, Kc = Pn[(int(f["panel_layer_id"]), int(f["panel_comp_idx"]))]
            _n, cl = cv2.connectedComponents((M[y0:y1, x0:x1] & Kc).astype(np.uint8), connectivity=8)
            F = np.zeros(M.shape, bool); F[y0:y1, x0:x1] = cl == int(f["comp_idx"])
            assert int(F.sum()) == int(f["area"]), (f["id"], int(F.sum()), f["area"])
            K = np.zeros(M.shape, bool); K[y0:y1, x0:x1] = Kc
            bx0, by0, bx1, by1 = json.loads(f["bbox"])
            H, W = M.shape
            cy0, cy1, cx0, cx1 = max(0, by0 - PAD), min(H, by1 + PAD), max(0, bx0 - PAD), min(W, bx1 + PAD)
            sl = (slice(cy0, cy1), slice(cx0, cx1))
            t = max(2, int(round(max(cy1 - cy0, cx1 - cx0) / 800)))
            im = np.full((cy1 - cy0, cx1 - cx0, 3), 255, np.uint8)
            im[M[sl]] = (190, 190, 190); im[F[sl]] = (250, 215, 170); im[line[sl]] = (0, 0, 0)
            im[outline(K[sl], t) & ~K[sl]] = (40, 40, 220); im[outline(F[sl], t)] = (230, 80, 0)
            im2 = np.full_like(im, 255); im2[M[sl]] = (60, 60, 60); im2[outline(F[sl], t)] = (230, 80, 0)
            ctx = comp_img.copy()
            cv2.rectangle(ctx, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (40, 40, 220), 3)
            cv2.rectangle(ctx, (int(bx0 * s) - 2, int(by0 * s) - 2), (int(bx1 * s) + 2, int(by1 * s) + 2), (230, 80, 0), 3)
            for name, img in (("face", im), ("layer", im2), ("page", ctx)):
                cv2.imwrite(os.path.join(outdir, f"{f['id']}_{name}.png"), img)
            print(f["id"], pid, f["fill_kind"], "面積", f["area"], flush=True)
            del M, F, K
        del line, Pn
    with open(os.path.join(outdir, "SHA256SUMS"), "w") as fo:
        for n in sorted(os.listdir(outdir)):
            if n.endswith(".png"): fo.write(f"{hashlib.sha256(open(os.path.join(outdir, n), 'rb').read()).hexdigest()}  {n}\n")
    print("枚数", sum(n.endswith(".png") for n in os.listdir(outdir)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
