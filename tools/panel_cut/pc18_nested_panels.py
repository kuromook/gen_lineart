"""PC18 コマの表 v2 の入れ子(登録 doc/pc18_register_nested_panels_20261211.md)。
入れ子 = 同じ頁の門を通った2行で、bbox が含まれ、内側の画素の 9 割以上が外側に重なる組。
数を印字し、外側のコマから 20 を引いて作者への問い(data/pc18/check/)を作る。
"""
import os, json, csv, random, collections
import numpy as np, cv2, duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data/pc18")
PREV = [os.path.join(ROOT, "data/pc4/pc4_text_only_preview_20261204.jsonl"), os.path.join(ROOT, "data/pc8/pc8_previews_order2_20261205.jsonl")]
SEED, N_MOSAIC, N_OTHER, PER_WORK = 20261211, 6, 14, 3


def comp_of(r, cache):
    k = (r["layer_id"], r["comp_idx"])
    if k not in cache:
        m = cv2.imread(os.path.join(ROOT, r["mask_file"]), 0) >= 128
        lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[1]
        x0, y0, x1, y1 = r["bbox"]; sub = lab[y0:y1, x0:x1]; ids, cnt = np.unique(sub[sub > 0], return_counts=True)
        cache[k] = lab == ids[np.argmax(cnt)]
    return cache[k]


def nests(c):
    cols = ["page_path", "layer_id", "comp_idx", "how", "bbox", "area", "era", "work", "mask_file"]
    rows = [dict(zip(cols, r)) for r in c.execute(f"select {','.join(cols)} from cp.panels_v2 where excluded is null or excluded=''").fetchall()]
    pg = collections.defaultdict(list)
    for r in rows: pg[r["page_path"]].append(r)
    out, nbbox = [], 0
    for p, R in pg.items():
        pairs = [(a, b) for a in R for b in R if a is not b and a["area"] > b["area"] and a["bbox"][0] <= b["bbox"][0] and a["bbox"][1] <= b["bbox"][1]
                 and b["bbox"][2] <= a["bbox"][2] and b["bbox"][3] <= a["bbox"][3]]
        nbbox += len(pairs); cache = {}
        for a, b in pairs:
            A, B = comp_of(a, cache), comp_of(b, cache)
            ov = float((A & B).sum() / B.sum())
            if ov >= 0.9: out.append((a, b, ov))
    return len(pg), nbbox, out


def ancestors(m, page, lid):
    names = []
    while lid is not None:
        r = m.execute("select name, parent_id from layers where page_path=? and layer_id=?", [page, lid]).fetchone()
        if not r: break
        names.append(r[0]); lid = r[1]
    return names


def main():
    os.makedirs(os.path.join(OUT, "check", "crops"), exist_ok=True)
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(ROOT, "../census_db/census_panels.duckdb"))
    m = duckdb.connect(os.path.join(ROOT, "../census_db/manuscripts.duckdb"), read_only=True)
    npages, nbbox, out = nests(c)
    outer = collections.defaultdict(list)
    for a, b, ov in out: outer[(a["page_path"], a["layer_id"], a["comp_idx"])].append((a, b))
    print(f"頁 {npages} / bbox の入れ子 {nbbox} / 画素で 9 割以上 {len(out)} 組・{len({k[0] for k in outer})} 頁・外側 {len(outer)}")
    print("年代(組):", collections.Counter(a["era"] for a, _b, _o in out), "/ 外側の how:", collections.Counter(a["how"] for a, _b, _o in out))
    info = {}
    for k, ab in outer.items():
        anc = ancestors(m, k[0], k[1])
        info[k] = dict(mosaic_ancestor=any("モザイク" in (n or "") for n in anc[1:]), outer_name=anc[0],
                       work=ab[0][0]["work"])
    print("外側で祖先にモザイク:", sum(v["mosaic_ancestor"] for v in info.values()))
    prev = {}
    for p in PREV:
        for l in open(p):
            r = json.loads(l)
            if r.get("preview") and r["page_path"] not in prev: prev[r["page_path"]] = os.path.join(ROOT, "..", r["preview"])
    rnd = random.Random(SEED); pick = []
    for want_mosaic, n in ((True, N_MOSAIC), (False, N_OTHER)):
        keys = sorted(k for k in outer if info[k]["mosaic_ancestor"] == want_mosaic)
        rnd.shuffle(keys); per_work, per_page = collections.Counter(), set()
        for k in keys:
            if len([x for x in pick if info[x]["mosaic_ancestor"] == want_mosaic]) >= n: break
            w = info[k]["work"]
            if per_work[w] >= PER_WORK or k[0] in per_page: continue
            per_work[w] += 1; per_page.add(k[0]); pick.append(k)
    items, lst = [], []
    for i, k in enumerate(pick, 1):
        qid = f"n{i:02d}"; ab = outer[k]; a = ab[0][0]
        img = cv2.imread(prev[k[0]]); h, w = img.shape[:2]
        cache = {}
        A = comp_of(a, cache); s = w / A.shape[1]
        def edge(M):
            Ms = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(Ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); return cs
        im = img.copy()
        for _a, b in ab: cv2.drawContours(im, edge(comp_of(b, cache)), -1, (230, 80, 0), 4)
        cv2.drawContours(im, edge(A), -1, (40, 40, 220), 6)
        im2 = img.copy(); ov = im2.copy(); ov[cv2.resize(A.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (40, 40, 220)
        im2 = cv2.addWeighted(ov, 0.35, im2, 0.65, 0)
        cv2.imwrite(os.path.join(OUT, "check", "crops", f"{qid}_marked.png"), im)
        cv2.imwrite(os.path.join(OUT, "check", "crops", f"{qid}_outer.png"), im2)
        cv2.imwrite(os.path.join(OUT, "check", "crops", f"{qid}_page.png"), img)
        items.append({"id": qid, "version": "pc18_v1",
                      "images": [{"src": f"crops/{qid}_marked.png", "caption": "赤 = 問うコマ、青 = その中に在るコマ", "target": True},
                                 {"src": f"crops/{qid}_outer.png", "caption": "赤く塗った所 = 問うコマの範囲"},
                                 {"src": f"crops/{qid}_page.png", "caption": "頁(印なし)"}]})
        lst.append(dict(id=qid, page_path=k[0], outer_layer_id=k[1], outer_comp_idx=k[2], outer_name=info[k]["outer_name"],
                        work=info[k]["work"], mosaic_ancestor=info[k]["mosaic_ancestor"], n_inner=len(ab),
                        inner=";".join(f"{b['layer_id']}:{b['comp_idx']}" for _a, b in ab), preview=prev[k[0]], scale=round(s, 6)))
        print(qid, info[k]["work"], "モザイクの下" if info[k]["mosaic_ancestor"] else "", "内側", len(ab), flush=True)
    q = {"interview_id": "pc18_nested_panels_20261211", "page_title": "大きいコマの中に別のコマがある頁 20",
         "question": "赤で囲ったものは何ですか?",
         "unit": "赤で囲ったコマ(頁の中で、他のコマを中に含んでいるもの)",
         "decides": "コマの表で、この形のコマをどう切るか(後ろのコマの見えている所だけにするか、コマから外すか)が決まる",
         "choices": [{"value": "behind", "label": "小さいコマの後ろにある大きいコマ", "help": "見えている所だけがこのコマ"},
                     {"value": "not_panel", "label": "コマではない", "help": "モザイク・作業用など"},
                     {"value": "inner_not_panel", "label": "赤がコマで、青の方がコマではない", "help": ""},
                     {"value": "other", "label": "その他", "help": "一言に書いてください"}],
         "items": items}
    json.dump(q, open(os.path.join(OUT, "check", "questions.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "check", "pc18_check_list.csv"), "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(lst[0])); wr.writeheader(); [wr.writerow(r) for r in lst]
    print("引いた:", len(pick), "/ モザイクの下", sum(r["mosaic_ancestor"] for r in lst), "/ 作品", collections.Counter(r["work"] for r in lst))


if __name__ == "__main__":
    main()
