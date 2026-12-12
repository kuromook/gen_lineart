"""PC18 追補2: 残りの外側 77 を全部、作者が裁定する問いを 3 便に分けて作る(data/pc18/check3/b1..b3)。
初期値(prefill): 外側が内側の祖先 → inner_not_panel / 面積 / 画布 ≥ 0.6 → whole_page / それ以外 → behind。
"""
import os, json, csv, random, collections
import numpy as np, cv2, duckdb
import pc18_nested_panels as N
from pc18b_rule_check import THR

OUT = os.path.join(N.ROOT, "data/pc18/check3")
SEED, SIZES = 20261213, (26, 26, 25)


def anc_ids(m, page, lid):
    ids = []
    while lid is not None:
        r = m.execute("select parent_id from layers where page_path=? and layer_id=?", [page, lid]).fetchone()
        if not r: break
        lid = r[0]; ids.append(lid)
    return ids


def main():
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(N.ROOT, "../census_db/census_panels.duckdb"))
    m = duckdb.connect(os.path.join(N.ROOT, "../census_db/manuscripts.duckdb"), read_only=True)
    _np, _nb, out = N.nests(c)
    outer = collections.defaultdict(list)
    for a, b, ov in out: outer[(a["page_path"], a["layer_id"], a["comp_idx"])].append((a, b))
    asked = set()
    for f in ("data/pc18/check/pc18_check_list.csv", "data/pc18/check2/pc18b_check_list.csv"):
        asked |= {(r["page_path"], int(r["outer_layer_id"]), int(r["outer_comp_idx"])) for r in csv.DictReader(open(os.path.join(N.ROOT, f)))}
    pool = sorted(k for k in outer if k not in asked)
    print(f"外側 {len(outer)} / 聞いた {len(asked & set(outer))} / 残り {len(pool)}")
    assert len(pool) == sum(SIZES), len(pool)
    random.Random(SEED).shuffle(pool)
    prev = {}
    for p in N.PREV:
        for l in open(p):
            r = json.loads(l)
            if r.get("preview") and r["page_path"] not in prev: prev[r["page_path"]] = os.path.join(N.ROOT, "..", r["preview"])
    base = json.load(open(os.path.join(N.ROOT, "data/pc18/check2/questions.json")))
    start = 0
    for bi, size in enumerate(SIZES, 1):
        d = os.path.join(OUT, f"b{bi}"); os.makedirs(os.path.join(d, "crops"), exist_ok=True)
        items, lst = [], []
        for j, k in enumerate(pool[start:start + size], 1):
            qid = f"o{bi}{j:02d}"; ab = outer[k]; a = ab[0][0]; cache = {}
            A = N.comp_of(a, cache); H, W = A.shape; ratio = a["area"] / (H * W)
            desc = any(k[1] in anc_ids(m, k[0], b["layer_id"]) for _a, b in ab)
            pre = "inner_not_panel" if desc else ("whole_page" if ratio >= THR else "behind")
            img = cv2.imread(prev[k[0]]); h, w = img.shape[:2]
            def edge(M):
                Ms = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                return cv2.findContours(Ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            im = img.copy()
            for _a, b in ab: cv2.drawContours(im, edge(N.comp_of(b, cache)), -1, (230, 80, 0), 4)
            cv2.drawContours(im, edge(A), -1, (40, 40, 220), 6)
            im2 = img.copy(); ov = im2.copy(); ov[cv2.resize(A.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (40, 40, 220)
            im2 = cv2.addWeighted(ov, 0.35, im2, 0.65, 0)
            for suf, x in (("marked", im), ("outer", im2), ("page", img)):
                cv2.imwrite(os.path.join(d, "crops", f"{qid}_{suf}.png"), x)
            items.append({"id": qid, "version": "pc18c_v1", "prefill": pre,
                          "images": [{"src": f"crops/{qid}_marked.png", "caption": "赤 = 問うコマ、青 = その中に在るコマ", "target": True},
                                     {"src": f"crops/{qid}_outer.png", "caption": "赤く塗った所 = 問うコマの範囲"},
                                     {"src": f"crops/{qid}_page.png", "caption": "頁(印なし)"}]})
            lst.append(dict(id=qid, ratio=round(ratio, 4), inner_in_outer_folder=desc, prefill=pre, page_path=k[0],
                            outer_layer_id=k[1], outer_comp_idx=k[2], work=a["work"], n_inner=len(ab),
                            inner=";".join(f"{b['layer_id']}:{b['comp_idx']}" for _a, b in ab), preview=prev[k[0]]))
        start += size
        q = dict(base, interview_id=f"pc18c_all_outers_b{bi}_20261212", page_title=f"大きいコマの中に別のコマがある頁(残り全部 {bi}/3)",
                 decides="コマの表 v3 で、このコマを外すか・見えている所だけにするか・中の青を外すかを決める(答えがそのまま表になる)。初期値は機械の推し、違えば押し直してください",
                 items=items)
        json.dump(q, open(os.path.join(d, "questions.json"), "w"), ensure_ascii=False, indent=1)
        with open(os.path.join(d, "list.csv"), "w", newline="") as fo:
            wr = csv.DictWriter(fo, fieldnames=list(lst[0])); wr.writeheader(); [wr.writerow(r) for r in lst]
        print(f"便 {bi}: {len(lst)} / 初期値", dict(collections.Counter(r["prefill"] for r in lst)),
              "/ 0.5〜0.6", [r["id"] for r in lst if 0.5 <= r["ratio"] < 0.6], "/ 作品", len({r["work"] for r in lst}), flush=True)


if __name__ == "__main__":
    main()
