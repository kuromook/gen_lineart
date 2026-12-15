"""Q47 30行: フォルダー `前面処理` の直下の層。A 名前 レイヤー* から20行 / C その他の名前(ホワイト処理 2 を含む)から10行。
表示の層だけ(自身と祖先。非表示は数を印字して引かない)。層で1作品 ≤ 2(A は ≤ 3)、全体で1作品 ≤ 3、同じ頁は1行、同じ頁の組は1候補。種 20261221。
出力 data/cpg/q47_draw30_20261215.csv / 画の一覧 outbox/q47_draw30_images_order_20261215.csv"""
import csv, collections, hashlib, random
P = list(csv.DictReader(open("data/cpg/q47_population_keys_20261215.csv", encoding="utf-8")))
st = lambda x: "A" if x["group"] == "A" else "C"
W = lambda x: x["year"] + "/" + x["work"]
sig = lambda x: (tuple(x["cpg_path"].split("\\")[-3:-1]), x["index"], x["n_px_canvas"])
print("層ごとの母集団", dict(collections.Counter(st(x) for x in P)), "/ うち非表示(引かない)", dict(collections.Counter(st(x) for x in P if x["hidden_self_or_ancestor"] == "1")))
rnd = random.Random(20261221); used_w = collections.Counter(); used_sig = set(); used_page = set(); out = []; skip = collections.Counter()
for S, N, cap in (("A", 20, 3), ("C", 10, 2)):
    c = sorted((x for x in P if st(x) == S and x["hidden_self_or_ancestor"] == "0"), key=lambda x: (x["cpg_path"], int(x["index"]))); rnd.shuffle(c); n = 0; ws = collections.Counter()
    for x in c:
        if n >= N: break
        if sig(x) in used_sig: skip[S, "同じ頁の組"] += 1; continue
        if x["cpg_path"] in used_page: skip[S, "同じ頁から2行目"] += 1; continue
        if ws[W(x)] >= cap: skip[S, f"層で1作品 ≤ {cap}"] += 1; continue
        if used_w[W(x)] >= 3: skip[S, "全体で1作品 ≤ 3"] += 1; continue
        out.append(dict(stratum=S, **x)); n += 1; ws[W(x)] += 1; used_w[W(x)] += 1; used_sig.add(sig(x)); used_page.add(x["cpg_path"])
print("引くときに飛ばした(層, 理由):", dict(skip))
for S in "AC":
    o = [x for x in out if x["stratum"] == S]
    print(f"{S}: {len(o)} 行 / 作品 {len({W(x) for x in o})} / 年 {sorted(collections.Counter(x['year'] for x in o).items())} / 名前 {dict(collections.Counter(x['name'] for x in o))} / 白 > 0 {sum(int(x['n_white']) > 0 for x in o)}")
fn = "data/cpg/q47_draw30_20261215.csv"
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
fo = "outbox/q47_draw30_images_order_20261215.csv"
with open(fo, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"])
    for i, x in enumerate(out, 1):
        w.writerow([f"q47_{i:02d}", "page", x["cpg_path"], "", "", "white"]); w.writerow([f"q47_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
print(fo, "行", 2 * len(out), hashlib.sha256(open(fo, "rb").read()).hexdigest())
