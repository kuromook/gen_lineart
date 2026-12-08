"""PC16 コマの中の面(登録 doc/pc16_register_faces_in_panels_order3_20261208.md)。
面 = (塗りの層の領域 ∩ コマの塊)の 8連結成分。層ごと。下限の面積は既定で使わない(floor=None)。

  checkL : 器具の点検(棒)。L の 20頁を L の入力・L の定義(コマ = 表示のフォルダーのマスクの 8連結の島、
           下限 6,000)で回し、L の面 1,088(`../lineart-fill-region/results/l45_faces_other_works_20261203.json`)と
           面の鍵・面積・in_line・support・leak を照らす。食い違いが 0 でなければ止まる。
"""
import sys, os, csv, json, collections
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def crop_panel(K):
    """画布の bool -> (y0, y1, x0, x1, 切り抜きの bool)。コマを画布の大きさで持たない(メモリ)。"""
    ys, xs = np.where(K)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    return (y0, y1, x0, x1, K[y0:y1, x0:x1].copy())


def faces_in_panels(line, panels, fills, floor=None, cut=None, on_layer=None):
    """line: 線の bool(画布)/ panels: [crop_panel の組] / fills: [(kind, layer_id, 読み出し関数 -> 画布の bool)]。
    塗りの層は 1枚ずつ読み、数えたら捨てる。on_layer(kind, lid, M, その層の面) は M が生きている間に呼ぶ。
    -> 面の dict の列(並びは コマ → 層 → 成分。旧版と同じ)。floor 未満は cut に数えて落とす(floor=None なら落とさない)。"""
    cut = cut if cut is not None else collections.Counter()
    pre = []
    for (y0, y1, x0, x1, Kc) in panels:
        Lc = line[y0:y1, x0:x1]
        near = cv2.dilate(Lc.astype(np.uint8), K3) > 0
        free = (~Lc & Kc).astype(np.uint8)
        _, lab = cv2.connectedComponents(free, connectivity=4)
        Kedge = Kc & ~(cv2.erode(Kc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        pre.append((Lc, near, free, lab, Kedge))
    out = []
    for fi, (kind, lid, load) in enumerate(fills):
        M = load(); mine = []
        for ki, (y0, y1, x0, x1, Kc) in enumerate(panels):
            Lc, near, free, lab, Kedge = pre[ki]
            m = M[y0:y1, x0:x1] & Kc
            if not m.any():
                continue
            n, cl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                a = int(st[i, cv2.CC_STAT_AREA])
                if floor is not None and a < floor:
                    cut[f"{kind} 小片(< {floor})"] += 1
                    continue
                F = cl == i
                edge = F & ~(cv2.erode(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                lf = lab[F & (free > 0)]
                lf = lf[lf > 0]
                comp = int((lab == np.bincount(lf).argmax()).sum()) if lf.size else 0
                bx, by, bw, bh = (int(v) for v in st[i, :4])
                fy, fx = np.argwhere(F[by:by + bh, bx:bx + bw])[0]
                mine.append(dict(kind=kind, layer=lid, koma=ki, box=[y0, y1, x0, x1], comp=i,
                                 area=a, bbox=[x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh],
                                 touches_panel_edge=bool((F & Kedge).any()),
                                 in_line=float((F & Lc).sum() / a),
                                 support=float((edge & near).sum() / max(1, edge.sum())), leak=float(comp / a),
                                 _seed=(y0 + by + int(fy), x0 + bx + int(fx)), _fi=fi))
        if on_layer is not None:
            on_layer(kind, lid, M, mine)
        del M
        out += mine
    out.sort(key=lambda f: (f["koma"], f["_fi"], f["comp"]))
    for f in out:
        del f["_fi"]
    return out


def checkL():
    sys.path.insert(0, os.path.join(ROOT, "../lineart-fill-region/tools/evaluation"))
    import l45_faces_other_works_20261203 as L45
    ref = json.load(open(os.path.join(ROOT, "../lineart-fill-region/results/l45_faces_other_works_20261203.json")))
    rows, meta = L45.page_meta()
    mine, cutL, cutM = [], collections.Counter(), collections.Counter()
    for pid in sorted(meta):
        line, koma, fills, c = L45.load_page(pid, rows)
        cutL += c
        fs = faces_in_panels(line, [crop_panel(K) for K in koma], [(k, l, (lambda M=M: M)) for k, l, M in fills],
                             floor=L45.FLOOR, cut=cutM)
        del koma, fills
        for f in fs: f["pid"] = pid; del f["_seed"]
        mine += fs
        print(pid, "面", len(fs), flush=True)
    key = lambda f: (f["pid"], f["layer"], f["koma"], f["comp"])
    A = {key(f): f for f in ref}; B = {key(f): f for f in mine}
    only_ref, only_mine = set(A) - set(B), set(B) - set(A)
    diff = collections.Counter()
    for k in set(A) & set(B):
        for col in ("kind", "area", "box"):
            if A[k][col] != B[k][col]: diff[col] += 1
        for col in ("in_line", "support", "leak"):
            if abs(A[k][col] - B[k][col]) > 1e-9: diff[col] += 1
    print(f"\nL の面 {len(ref)} / PC の面 {len(mine)} / L にだけ {len(only_ref)} / PC にだけ {len(only_mine)} / 値の食い違い {dict(diff)}")
    print("小片で落とした数(L の印字の列と同じ定義): PC", dict(cutM))
    ok = not only_ref and not only_mine and not diff and len(ref) == len(mine)
    print("器具の点検:", "食い違い 0(通った)" if ok else "食い違いあり(止まる)")
    return ok


DEL = os.path.join(ROOT, "data/census/pc3_layers_20261208")
CHK = os.path.join(DEL, "pc_order3_layers_images_check_20261208.csv")
IMG = os.path.join(DEL, "pc_order3_layers_images_20261208")
OUT = os.path.join(ROOT, "data/pc16")
KIND = {"fill_mask": "ベタ(塗りつぶし層)", "tone_mask": "トーン", "ink_layer": "墨の塗り(名前の推しの層)"}


def panels_of(c, page, cut):
    rows = c.execute("""select layer_id, comp_idx, bbox, mask_file, how from cp.panels_v2
        where page_path=? and (excluded is null or excluded='') order by layer_id, comp_idx""", [page]).fetchall()
    out, cache = [], {}
    for lid, ci, bb, mf, how in rows:
        if mf not in cache:
            m = cv2.imread(os.path.join(ROOT, mf), cv2.IMREAD_GRAYSCALE)
            cache[mf] = cv2.connectedComponents((m >= 128).astype(np.uint8), connectivity=8)[1]
        lab = cache[mf]; x0, y0, x1, y1 = bb
        sub = lab[y0:y1, x0:x1]; ids, cnt = np.unique(sub[sub > 0], return_counts=True)
        out.append(((int(lid), int(ci), how), crop_panel(lab == ids[np.argmax(cnt)])))
    del cache
    return out


def _read_fill(f, k):
    if k == "ink_layer":
        a = cv2.imread(f, cv2.IMREAD_UNCHANGED); g = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
        return (a[..., 3] >= 128) & (g < 128)
    return cv2.imread(f, 0) >= 128


def load_new(rows, cut):
    """-> (線の bool, [(kind, layer_id, 読み出し関数)])。落とす判定のために層を一度読み、すぐ捨てる。"""
    H, W = int(rows[0]["canvas_h"]), int(rows[0]["canvas_w"])
    line = np.zeros((H, W), bool); fills = []
    for r in rows:
        k = r["kind"]
        if k == "page": continue
        f = os.path.join(IMG, r["file"]) if r["file"] else None
        vis = r["visible_effective"] == "1"
        if k == "line":
            if not vis: cut["線 非表示"] += 1; continue
            a = cv2.imread(f, cv2.IMREAD_UNCHANGED); g = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
            line |= (a[..., 3] >= 128) & (g < 128); del a, g; continue
        kind = KIND[k]
        if not vis: cut[f"{kind} 非表示"] += 1; continue
        if r["state"].startswith("空"): cut[f"{kind} 空({r['state']})"] += 1; continue
        m = _read_fill(f, k)
        if k != "ink_layer" and m.all(): cut[f"{kind} マスクが画布の全部"] += 1; continue
        if not m.any(): cut[f"{kind} 128 以上が無い"] += 1; continue
        del m
        fills.append((kind, int(r["layer_id"]), (lambda f=f, k=k: _read_fill(f, k))))
    return line, fills


PAGES = os.path.join(OUT, "pages")


def run_page(pid):
    """1頁を走らせ data/pc16/pages/<pid>.jsonl と <pid>.cut.json を書く(別プロセスで呼ぶ)。"""
    import duckdb
    os.makedirs(PAGES, exist_ok=True)
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(ROOT, "../census_db/census_panels.duckdb"))
    rows = [r for r in csv.DictReader(open(CHK, encoding="utf-8-sig")) if r["page_id"] == pid]
    page = [r for r in rows if r["kind"] == "page"][0]["page_path"]
    meta = {r["page_path"]: (r["era"], r["work"]) for r in csv.DictReader(open(os.path.join(OUT, "pc_order3_pages_20261208.csv")))}
    cut = collections.Counter()
    line, fills = load_new(rows, cut)
    P = panels_of(c, page, cut)
    union = np.zeros(line.shape, bool)
    for _k, (y0, y1, x0, x1, Kc) in P: union[y0:y1, x0:x1] |= Kc

    def on_layer(kind, lid, M, fs):
        # 面の島(同じ層の画布の 8連結の成分。面は島の部分集合なので、面の1画素の札が島)が いくつのコマに触れ、コマの外に何画素あるか
        if not fs: return
        _n, lab = cv2.connectedComponents(M.astype(np.uint8), connectivity=8)
        outside = np.bincount(lab[~union], minlength=_n)
        touch = collections.Counter()
        for _k, (y0, y1, x0, x1, Kc) in P:
            for v in np.unique(lab[y0:y1, x0:x1][Kc]): touch[int(v)] += 1
        for f in fs:
            isl = int(lab[f["_seed"]]); assert isl > 0
            f["island_n_panels"] = touch[isl]; f["island_outside_panels_px"] = int(outside[isl])
        del lab

    fs = faces_in_panels(line, [p for _k, p in P], fills, floor=None, cut=cut, on_layer=on_layer)
    for f in fs:
        k = P[f["koma"]][0]; del f["_seed"]
        f.update(page_id=pid, page_path=page, era=meta[page][0], work=meta[page][1],
                 panel_layer_id=k[0], panel_comp_idx=k[1], panel_how=k[2])
    tmp = os.path.join(PAGES, pid + ".jsonl.part")
    with open(tmp, "w") as fo:
        for f in fs: fo.write(json.dumps(f, ensure_ascii=False) + "\n")
    json.dump(dict(cut, _panels=len(P), _fills=len(fills)), open(os.path.join(PAGES, pid + ".cut.json"), "w"), ensure_ascii=False)
    os.replace(tmp, os.path.join(PAGES, pid + ".jsonl"))
    print(pid, meta[page], "コマ", len(P), "塗りの層", len(fills), "面", len(fs), flush=True)


def run():
    """頁ごとに別プロセスで run_page を回す。済んだ頁(.jsonl が在る)は飛ばす。"""
    import subprocess
    pids = sorted({r["page_id"] for r in csv.DictReader(open(CHK, encoding="utf-8-sig"))})
    for pid in pids:
        if os.path.exists(os.path.join(PAGES, pid + ".jsonl")): continue
        rc = subprocess.call([sys.executable, "-W", "ignore", os.path.abspath(__file__), "page", pid])
        if rc != 0: print(pid, "失敗 rc", rc, flush=True); return
    summary(pids)


def summary(pids):
    import hashlib
    allf, cut = [], collections.Counter()
    for pid in pids:
        allf += [json.loads(l) for l in open(os.path.join(PAGES, pid + ".jsonl"))]
        cut.update({k: v for k, v in json.load(open(os.path.join(PAGES, pid + ".cut.json"))).items() if not k.startswith("_")})
    out = os.path.join(OUT, "pc16_faces_20261208.jsonl")
    with open(out, "w") as fo:
        for f in allf: fo.write(json.dumps(f, ensure_ascii=False) + "\n")
    print("\n落としたもの(理由別):")
    for k, v in sorted(cut.items()): print(f"  {v:6d}  {k}")
    for era in ("pre2023b", "2023b+"):
        E = [f for f in allf if f["era"] == era]
        print(f"\n[{era}] 面 {len(E)} / 6,000 以上 {sum(f['area'] >= 6000 for f in E)} / 2つ以上のコマにまたがる島の面 {sum(f['island_n_panels'] >= 2 for f in E)}")
        for kind in KIND.values():
            K = [f["area"] for f in E if f["kind"] == kind]
            if K: print(f"  {kind}: 面 {len(K)} 面積の分位 10/50/90 = {np.percentile(K, [10, 50, 90]).astype(int).tolist()} / 6,000 未満 {sum(a < 6000 for a in K)}")
        for w in sorted({f['work'] for f in E}):
            W_ = [f for f in E if f["work"] == w]
            print(f"    {w}: 面 {len(W_)}(≥6,000 {sum(f['area'] >= 6000 for f in W_)})")
    print("→", out, hashlib.sha256(open(out, "rb").read()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1:] == ["checkL"]:
        sys.exit(0 if checkL() else 1)
    if sys.argv[1:] == ["run"]:
        run()
    if sys.argv[1:2] == ["page"]:
        run_page(sys.argv[2])
