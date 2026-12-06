"""PC13(登録 doc/pc13_register_r5_vs_vector_panels_20261206.md + 追補1)。
R5(Track Q の器具、値を動かさない)の区画を、表 v2 の決定論のコマ(vector_polygon、門で外れない行)と照らす。
腕: R5 / R2 / 白の連結成分(q18_r2.regions を墨そのままに)/ 頁全体を1コマ(帰無)。
対: IoU の大きい順の貪欲で 1対1。主 0.5、0.3・0.7 は印字だけ。
棒: 層の種類(raster / vector)ごと、2023b 以降の層で、R5 の再現率 >= 0.80 かつ R2・白の連結成分の両方より高い。
"""
import sys, os, csv, json, hashlib, collections
from multiprocessing import Pool
import numpy as np, cv2, duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QT = os.path.join(ROOT, "../lineart-layer-exclusion/tools/exclusion")
sys.path.insert(0, QT)
import q13_panels as Q, q18_r2 as M, q25_r5 as R5  # noqa

DEL = os.path.join(ROOT, "data/census/pc4_frame_layers_20261206")
IMG = os.path.join(DEL, "pc_order4_frame_layers_images_20261206")
CHK = os.path.join(DEL, "pc_order4_frame_layers_images_check_20261206.csv")
LAYERS = os.path.join(ROOT, "data/census/panel_cut_layers_20261203/panel_cut_layers_20261203.csv")
OUT = os.path.join(ROOT, "data/pc13")
THS = (0.3, 0.5, 0.7)
ARMS = ("R5", "R2", "white", "whole")


def truth_masks(rows, W, H):
    out, cache = [], {}
    for r in rows:
        mf = r["mask_file"]
        if mf not in cache:
            m = cv2.imread(os.path.join(ROOT, mf), cv2.IMREAD_GRAYSCALE)
            _n, lab = cv2.connectedComponents((m >= 128).astype(np.uint8), connectivity=8)
            cache[mf] = lab
        lab = cache[mf]
        x0, y0, x1, y1 = r["bbox"]
        sub = lab[y0:y1, x0:x1]
        ids, cnt = np.unique(sub[sub > 0], return_counts=True)
        comp = (lab == ids[np.argmax(cnt)]).astype(np.uint8) * 255
        out.append(cv2.resize(comp, (W, H), interpolation=cv2.INTER_AREA) >= 128)
    return out


def pair(T, P, th):
    if not T or not P: return 0, np.zeros((len(T), len(P)))
    inter = np.array([[(t & p).sum() for p in P] for t in T], float)
    at = np.array([t.sum() for t in T], float); ap = np.array([p.sum() for p in P], float)
    iou = inter / (at[:, None] + ap[None, :] - inter)
    cand = sorted(((iou[i, j], i, j) for i in range(len(T)) for j in range(len(P)) if iou[i, j] >= th), reverse=True)
    ut, up, k = set(), set(), 0
    for _v, i, j in cand:
        if i in ut or j in up: continue
        ut.add(i); up.add(j); k += 1
    return k, inter


def classify(T, P, inter, k):
    if not T or not P: return ["other"]
    at = np.array([t.sum() for t in T], float); ap = np.array([p.sum() for p in P], float)
    split = any(((inter[i] / ap) >= 0.5).sum() >= 2 for i in range(len(T)))
    merge = any(((inter[:, j] / at) >= 0.5).sum() >= 2 for j in range(len(P)))
    if k == len(T) == len(P): return ["match"]
    c = (["split"] if split else []) + (["merge"] if merge else [])
    return c or ["other"]


def job(t):
    meta, trows = t
    g = cv2.imread(os.path.join(IMG, meta["file"]), cv2.IMREAD_GRAYSCALE)
    H, W = g.shape
    img = np.where(g < 128, 0, 255).astype(np.uint8)
    res = {"req_id": meta["req_id"], "n_ink": int((img < 128).sum()), "layer_md5": hashlib.md5(g.tobytes()).hexdigest()}
    if res["n_ink"] == 0:
        res["drop"] = "layer_blank"; return res
    sw = Q.stroke_width(img)
    T = truth_masks(trows, W, H)
    arms = {"R5": R5.arm_R5(img, sw), "R2": M.arm_R2(img, sw), "white": M.regions(img < 128, sw),
            "whole": [np.ones((H, W), bool)]}
    res.update({"sw": float(sw), "n_true": len(T)})
    for a, P in arms.items():
        for th in THS:
            k, inter = pair(T, P, th)
            res[f"{a}_k{th}"] = k
            if th == 0.5: res[f"{a}_cls"] = classify(T, P, inter, k)
        res[f"{a}_n"] = len(P)
    np.save(os.path.join(OUT, "labels", f"{meta['req_id']}_r5.npy"),
            sum((i + 1) * m.astype(np.int16) for i, m in enumerate(arms["R5"])) if arms["R5"] else np.zeros((H, W), np.int16))
    return res


def main():
    os.makedirs(os.path.join(OUT, "labels"), exist_ok=True)
    chk = [r for r in csv.DictReader(open(CHK, encoding="utf-8")) if r["kind"] == "layer"]
    kind = {(r["page_path"], r["layer_id"]): r["v_layer_kind"] for r in csv.DictReader(open(LAYERS, encoding="utf-8"))}
    c = duckdb.connect(os.path.join(ROOT, "../census_db/census_panels.duckdb"), read_only=True)
    tally = collections.Counter(); jobs, metas = [], {}
    for r in chk:
        if r["status"] != "描いた": tally[f"dropped: not_drawn {r['status']}"] += 1; continue
        rows = c.execute("""select layer_id, comp_idx, bbox, mask_file, era, work from panels_v2
            where page_path=? and (excluded is null or excluded='') and how='vector_polygon' order by layer_id, comp_idx""",
                         [r["page_path"]]).fetchall()
        trows = [{"bbox": x[2], "mask_file": x[3]} for x in rows]
        m = {**r, "era": rows[0][4], "work": rows[0][5], "kind": kind[(r["page_path"], r["layer_id"])],
             "hidden_layer": r["layer_shown_bit0"] == "0"}
        metas[r["req_id"]] = m; jobs.append((m, trows))
    with Pool(8) as p: res = p.map(job, jobs)
    # 同じ層の画の組(落とさず数え、組の最初だけの値も並べる)
    grp = collections.defaultdict(list)
    for x in res: grp[x["layer_md5"]].append(x["req_id"])
    first = {v[0] for v in grp.values()}
    out = []
    for x in res:
        m = metas[x["req_id"]]
        x.update({k: m[k] for k in ("page_path", "layer_id", "work", "era", "kind", "hidden_layer")})
        x["dup_group_size"] = len(grp[x["layer_md5"]]); x["dup_first"] = x["req_id"] in first
        out.append(x)
        if "drop" in x: tally[f"dropped: {x['drop']}"] += 1
    with open(os.path.join(OUT, "pc13_r5_vs_vector_20261206.jsonl"), "w") as f:
        for x in out: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    report(out, tally)


def line(rows, th=0.5):
    nt = sum(r["n_true"] for r in rows)
    s = []
    for a in ARMS:
        k = sum(r[f"{a}_k{th}"] for r in rows); n = sum(r[f"{a}_n"] for r in rows)
        s.append(f"{a} {k}/{nt}={k / nt:.3f}(精度 {k}/{n})" if nt else f"{a} -")
    return " | ".join(s)


def report(out, tally):
    print("PC13 R5 対 表 v2 の vector_polygon(IoU 1対1)")
    for k, v in sorted(tally.items()): print("   ", k, v)
    ok = [r for r in out if "drop" not in r]
    print("当てた層", len(ok), "/ 同じ層の画の組に入る層", sum(r["dup_group_size"] > 1 for r in ok), "/ 非表示の層", sum(r["hidden_layer"] for r in ok))
    for kind in ("raster", "vector"):
        for era in ("2023b+", "pre2023b"):
            rows = [r for r in ok if r["kind"] == kind and r["era"] == era]
            if not rows: continue
            print(f"\n[{kind} / {era}] 層 {len(rows)} 正解のコマ {sum(r['n_true'] for r in rows)}")
            for th in THS: print(f"  IoU>={th}: {line(rows, th)}")
            d = [r for r in rows if r["dup_first"]]
            print(f"  同じ画の組を1つに数えた 層 {len(d)}: {line(d)}")
            for a in ARMS:
                cc = collections.Counter(c for r in rows for c in r[f'{a}_cls'])
                print(f"  頁の分類 {a}: " + ", ".join(f"{k} {cc[k]}" for k in ("match", "split", "merge", "other")))
            if era == "2023b+":
                rec = {a: sum(r[f"{a}_k0.5"] for r in rows) / sum(r["n_true"] for r in rows) for a in ARMS}
                ok_bar = rec["R5"] >= 0.80 and rec["R5"] > rec["R2"] and rec["R5"] > rec["white"]
                print(f"  棒(R5 >= 0.80 かつ R2・white より上): {'届いた' if ok_bar else '届かない'}")
            for w in sorted({r['work'] for r in rows}):
                ww = [r for r in rows if r["work"] == w]
                print(f"    {w} 層 {len(ww)}: {line(ww)}")


if __name__ == "__main__":
    main()
