"""PC18 追補1 第2便: 規則(外側のコマの面積 / 画布 ≥ 0.6 → 頁全体)を標本外の 20 で作者と照らす問いを作る。
母集団 = 入れ子の外側 117 − 第1便 20。層 0.4 未満 6 / 0.4〜0.8 8 / 0.8 以上 6、seed 20261212、1作品 3、1頁 1。
出力 data/pc18/check2/(questions.json・pc18b_check_list.csv・crops/)。絵は第1便と同じ。
"""
import os, json, csv, random, collections
import numpy as np, cv2, duckdb
import pc18_nested_panels as N

OUT = os.path.join(N.ROOT, "data/pc18/check2")
SEED, PER_WORK, THR = 20261212, 3, 0.6
STRATA = [("lt0.4", 0.0, 0.4, 6), ("0.4-0.8", 0.4, 0.8, 8), ("ge0.8", 0.8, 1.01, 6)]


def main():
    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(N.ROOT, "../census_db/census_panels.duckdb"))
    m = duckdb.connect(os.path.join(N.ROOT, "../census_db/manuscripts.duckdb"), read_only=True)
    _np, _nb, out = N.nests(c)
    outer = collections.defaultdict(list)
    for a, b, ov in out: outer[(a["page_path"], a["layer_id"], a["comp_idx"])].append((a, b))
    asked = {(r["page_path"], int(r["outer_layer_id"]), int(r["outer_comp_idx"]))
             for r in csv.DictReader(open(os.path.join(N.ROOT, "data/pc18/check/pc18_check_list.csv")))}
    info = {}
    for k, ab in outer.items():
        a = ab[0][0]; h, w = cv2.imread(os.path.join(N.ROOT, a["mask_file"]), 0).shape
        anc = N.ancestors(m, k[0], k[1])
        info[k] = dict(ratio=a["area"] / (h * w), work=a["work"], outer_name=anc[0],
                       mosaic_ancestor=any("モザイク" in (n or "") for n in anc[1:]))
    pool = sorted(k for k in outer if k not in asked)
    print(f"外側 {len(outer)} / 第1便 {len(asked & set(outer))} / 母集団 {len(pool)}")
    for name, lo, hi, _n in STRATA:
        ks = [k for k in pool if lo <= info[k]["ratio"] < hi]
        print(f"  層 {name}: {len(ks)}(モザイクの祖先 {sum(info[k]['mosaic_ancestor'] for k in ks)})")
    want = {s[0]: s[3] for s in STRATA}
    mid = [k for k in pool if 0.4 <= info[k]["ratio"] < 0.8]
    if len(mid) < want["0.4-0.8"]:  # 追補1: 足りなければ全部入れ、残りを両端へ半々
        short = want["0.4-0.8"] - len(mid); want["0.4-0.8"] = len(mid)
        want["lt0.4"] += short // 2; want["ge0.8"] += short - short // 2
    print("層ごとに引く数:", want)
    rnd = random.Random(SEED); pick, per_work, per_page, skipped = [], collections.Counter(), set(), collections.Counter()
    for name, lo, hi, _n in STRATA:
        ks = [k for k in pool if lo <= info[k]["ratio"] < hi]; rnd.shuffle(ks); got = 0
        for k in ks:
            if got >= want[name]: break
            if per_work[info[k]["work"]] >= PER_WORK: skipped["1作品 3 を超える"] += 1; continue
            if k[0] in per_page: skipped["同じ頁"] += 1; continue
            per_work[info[k]["work"]] += 1; per_page.add(k[0]); pick.append((name, k)); got += 1
        if got < want[name]: print(f"  層 {name}: 引けたのは {got}/{want[name]}")
    short = 20 - len(pick)  # 追補1b: 足りない分は 0.4〜0.8 の残りから(0.5〜0.6 を先に)、1作品 3・1頁 1 はそのまま
    if short > 0:
        rest = [k for k in pool if 0.4 <= info[k]["ratio"] < 0.8 and k not in {x for _n, x in pick}]
        rnd.shuffle(rest); rest.sort(key=lambda k: not (0.5 <= info[k]["ratio"] < 0.6)); got = 0
        for k in rest:
            if got >= short: break
            if per_work[info[k]["work"]] >= PER_WORK: skipped["足し: 1作品 3 を超える"] += 1; continue
            if k[0] in per_page: skipped["足し: 同じ頁"] += 1; continue
            per_work[info[k]["work"]] += 1; per_page.add(k[0]); pick.append(("0.4-0.8+", k)); got += 1
        print(f"足し(0.4〜0.8 の残りから): {got}/{short}")
    print("飛ばした(理由別):", dict(skipped))
    prev = {}
    for p in N.PREV:
        for l in open(p):
            r = json.loads(l)
            if r.get("preview") and r["page_path"] not in prev: prev[r["page_path"]] = os.path.join(N.ROOT, "..", r["preview"])
    rnd.shuffle(pick)  # 層の順に見せない
    items, lst = [], []
    for i, (name, k) in enumerate(pick, 1):
        qid = f"m{i:02d}"; ab = outer[k]; a = ab[0][0]
        img = cv2.imread(prev[k[0]]); h, w = img.shape[:2]; cache = {}
        A = N.comp_of(a, cache)
        def edge(M):
            Ms = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            return cv2.findContours(Ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        im = img.copy()
        for _a, b in ab: cv2.drawContours(im, edge(N.comp_of(b, cache)), -1, (230, 80, 0), 4)
        cv2.drawContours(im, edge(A), -1, (40, 40, 220), 6)
        im2 = img.copy(); ov = im2.copy(); ov[cv2.resize(A.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0] = (40, 40, 220)
        im2 = cv2.addWeighted(ov, 0.35, im2, 0.65, 0)
        for suf, x in (("marked", im), ("outer", im2), ("page", img)):
            cv2.imwrite(os.path.join(OUT, "crops", f"{qid}_{suf}.png"), x)
        items.append({"id": qid, "version": "pc18b_v1",
                      "images": [{"src": f"crops/{qid}_marked.png", "caption": "赤 = 問うコマ、青 = その中に在るコマ", "target": True},
                                 {"src": f"crops/{qid}_outer.png", "caption": "赤く塗った所 = 問うコマの範囲"},
                                 {"src": f"crops/{qid}_page.png", "caption": "頁(印なし)"}]})
        r = info[k]["ratio"]
        lst.append(dict(id=qid, stratum=name, ratio=round(r, 4), rule="whole_page" if r >= THR else "behind",
                        page_path=k[0], outer_layer_id=k[1], outer_comp_idx=k[2], outer_name=info[k]["outer_name"],
                        work=info[k]["work"], mosaic_ancestor=info[k]["mosaic_ancestor"], n_inner=len(ab),
                        inner=";".join(f"{b['layer_id']}:{b['comp_idx']}" for _a, b in ab), preview=prev[k[0]]))
    q = {"interview_id": "pc18b_rule_check_20261211", "page_title": "大きいコマの中に別のコマがある頁 20(2回目)",
         "question": "赤で囲ったものは何ですか?",
         "unit": "赤で囲ったコマ(頁の中で、他のコマを中に含んでいるもの)",
         "decides": "コマの表で、この形のコマを外すか、見えている所だけにするかを決める規則が合っているかを確かめる",
         "choices": [{"value": "whole_page", "label": "赤はページ全体(青が手前のコマ)", "help": "コマではない"},
                     {"value": "behind", "label": "小さいコマの後ろにある大きいコマ", "help": "ぶち抜きの奥のコマなど。見えている所だけがこのコマ"},
                     {"value": "not_panel", "label": "コマではない", "help": "モザイク・作業用など"},
                     {"value": "inner_not_panel", "label": "赤がコマで、青の方がコマではない", "help": ""},
                     {"value": "other", "label": "その他", "help": "一言に書いてください"}],
         "items": items}
    json.dump(q, open(os.path.join(OUT, "questions.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "pc18b_check_list.csv"), "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(lst[0])); wr.writeheader(); [wr.writerow(r) for r in lst]
    print("引いた:", len(lst), "/ 層", collections.Counter(r["stratum"] for r in lst), "/ 規則", collections.Counter(r["rule"] for r in lst),
          "/ モザイクの祖先", sum(r["mosaic_ancestor"] for r in lst))
    print("作品:", collections.Counter(r["work"] for r in lst))
    print("0.5〜0.6:", [(r["id"], r["ratio"]) for r in lst if 0.5 <= r["ratio"] < 0.6])


if __name__ == "__main__":
    main()
