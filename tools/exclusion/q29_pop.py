"""Q29(doc/q29_effect_lines_per_panel_r5_widen_registration_20261125.md)の足す層と R5 の区画。
落とした層は理由別に印字(規律9)。出力 data/q29/: add_layers.csv・r5_labels/<page_key>.png(uint16)・pop_print.txt
"""
import csv, collections, glob, os, sys, json, hashlib
import numpy as np, cv2
sys.path.insert(0, "tools/exclusion")
D = "data/census/"
OUT = "data/q29/"
UNUSABLE_Q = {"q17_02", "q20_09", "q20_11", "q20_19", "q22_037", "q22_046"}  # 作者の頁の答え(登録の落とし1)


def main():
    L = collections.defaultdict(list)
    for r in csv.DictReader(open(D + "q_frame_likeness_layers_20261121.csv")):
        if r["set"] == "main" and r["cand_cls"] == "名前の候補(コマN・枠型)":
            L[r["page_path"]].append(r)
    one = {p: L[p][0]["layer_id"] for p in L if len(L[p]) == 1}
    q11 = list(csv.DictReader(open("data/q11/q11_per_panel_layers_v2_20261120.csv")))
    nof = [r for r in q11 if r["koma_note"].startswith("ファイルにコマ枠の列")]
    add = [r for r in nof if r["page_path"] in one]
    print("コマ枠の列が無い層", len(nof), "/ R5 の範囲", len(add), "層", len({r['page_path'] for r in add}), "頁")
    # 枠の層の画: census の便の対応表から (page_path, layer_id) → ファイル、q → page_path
    img, qpage = {}, {}
    for f in sorted(glob.glob(D + "*_check_*.csv")):
        d = f[:-4].replace("_check_", "_")
        if not os.path.isdir(d):
            continue
        for r in csv.DictReader(open(f)):
            if "q" not in r or "kind" not in r:
                continue
            qpage.setdefault(r["q"], r["page_path"])
            if r["kind"] == "layer" and r.get("file"):
                img.setdefault((r["page_path"], r["layer_id"]), os.path.join(d, r["file"]))
    unusable_pages = {qpage[q] for q in UNUSABLE_Q if q in qpage}
    assert len(unusable_pages) == len(UNUSABLE_Q), (UNUSABLE_Q - set(qpage))
    r5q = {r["page_path"]: r["q"] for r in csv.DictReader(open("data/frames/q22_pop_20261124.csv"))}
    drop = collections.Counter(); keep = []
    for r in add:
        p = r["page_path"]; fl = one[p]
        if p in unusable_pages:
            drop["作者: 枠の層が使えない頁"] += 1; continue
        if (p, fl) not in img:
            drop["枠の層の画が手元に無い"] += 1; continue
        keep.append((r, fl))
    print("落とした(理由別)", dict(drop), "/ 残る", len(keep), "層", len({r['page_path'] for r, _ in keep}), "頁")
    print("  set ごと", dict(collections.Counter(r["set"] for r, _ in keep)))
    from q13_panels import stroke_width
    from q25_r5 import arm_R5
    os.makedirs(OUT + "r5_labels", exist_ok=True)
    pages = {}; src = collections.Counter()
    for r, fl in keep:
        p = r["page_path"]
        if p in pages:
            continue
        key = hashlib.md5(p.encode()).hexdigest()[:12]
        q = r5q.get(p)
        if q and os.path.exists(f"data/frames/q22_run_r5/{q}_r5_labels.npy"):
            lab = np.load(f"data/frames/q22_run_r5/{q}_r5_labels.npy"); src["Q22 の R5 区画"] += 1
        else:
            g = cv2.imread(img[(p, fl)], cv2.IMREAD_GRAYSCALE)
            bw = np.where(g < 128, 0, 255).astype(np.uint8)
            masks = arm_R5(bw, stroke_width(bw))
            lab = np.zeros(bw.shape, np.uint16)
            for i, m in enumerate(masks, 1):
                lab[m] = i
            src["この器具で R5"] += 1
        img_md5 = hashlib.md5(open(img[(p, fl)], "rb").read()).hexdigest()
        cv2.imwrite(OUT + f"r5_labels/{key}.png", lab.astype(np.uint16))
        pages[p] = {"key": key, "frame_layer_id": fl, "n_panels": int(lab.max()), "frame_img_md5": img_md5,
                    "shape": list(lab.shape)}
    print("区画の出どころ", dict(src), "/ コマ 0 の頁", sum(v["n_panels"] == 0 for v in pages.values()))
    dup = collections.defaultdict(list)
    for p, v in pages.items():
        dup[v["frame_img_md5"]].append(p)
    print("同じ枠の層の画の組", sum(len(v) > 1 for v in dup.values()))
    with open(OUT + "add_layers.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["page_path", "layer_id", "set", "label_png", "frame_layer_id", "n_panels"])
        for r, fl in keep:
            v = pages[r["page_path"]]
            w.writerow([r["page_path"], r["layer_id"], r["set"], f"r5_labels/{v['key']}.png", fl, v["n_panels"]])
    json.dump(pages, open(OUT + "pages.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
