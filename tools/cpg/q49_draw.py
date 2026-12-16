"""Q49 30行(登録 doc/q49_cpg_front_layer_named_layer_kuro_keshi_registration_20261216.md):
X: 表示の層で描いた画素が Q47 の幅の外(< 3,956 か > 79,612)から一様に10行(先に引く)/ U: 残りの表示の層から一様に20行。
層ごとに1作品 <= 2、全体で1作品 <= 3、同じ頁は1行、同じ頁の組は1候補、種 20261225。
出力 data/cpg/q49_draw30_20261216.csv / 画の一覧 outbox/q49_draw30_images_order_20261216.csv"""
import csv, collections, hashlib, random
P = list(csv.DictReader(open("data/cpg/q49_population_keys_20261216.csv", encoding="utf-8")))
W = lambda x: x["year"] + "/" + x["work"]
sig = lambda x: (tuple(x["cpg_path"].split("\\")[-3:-1]), x["index"], x["n_px_canvas"])
out_rng = lambda x: int(x["n_px_canvas"]) < 3956 or int(x["n_px_canvas"]) > 79612
vis = sorted((x for x in P if x["hidden_self_or_ancestor"] == "0"), key=lambda x: (x["cpg_path"], int(x["index"])))
print(f"母集団 {len(P)} / 表示 {len(vis)}(X の候補 {sum(out_rng(x) for x in vis)})/ 非表示(引かない) {len(P) - len(vis)}")
rnd = random.Random(20261225); used_w = collections.Counter(); used_sig = set(); used_page = set(); out = []; skip = collections.Counter()
for S, N, pool in (("X", 10, [x for x in vis if out_rng(x)]), ("U", 20, None)):
    c = list(pool) if pool is not None else [x for x in vis if (x["cpg_path"], x["index"]) not in {(o["cpg_path"], o["index"]) for o in out}]
    rnd.shuffle(c); n = 0; ws = collections.Counter()
    for x in c:
        if n >= N: break
        if sig(x) in used_sig: skip[S, "同じ頁の組"] += 1; continue
        if x["cpg_path"] in used_page: skip[S, "同じ頁から2行目"] += 1; continue
        if ws[W(x)] >= 2: skip[S, "層で1作品 <= 2"] += 1; continue
        if used_w[W(x)] >= 3: skip[S, "全体で1作品 <= 3"] += 1; continue
        out.append(dict(stratum=S, **x)); n += 1; ws[W(x)] += 1; used_w[W(x)] += 1; used_sig.add(sig(x)); used_page.add(x["cpg_path"])
print("引くときに飛ばした(層, 理由):", dict(skip))
for S in "UX":
    o = [x for x in out if x["stratum"] == S]; px = sorted(int(x["n_px_canvas"]) for x in o)
    print(f"{S}: {len(o)} 行 / 作品 {len({W(x) for x in o})} / 年 {sorted(collections.Counter(x['year'] for x in o).items())} / 画素 {px[0]}〜{px[-1]}(Q47 の幅の外 {sum(out_rng(x) for x in o)})")
fn = "data/cpg/q49_draw30_20261216.csv"
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
fo = "outbox/q49_draw30_images_order_20261216.csv"
with open(fo, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"])
    for i, x in enumerate(out, 1):
        w.writerow([f"q49_{i:02d}", "page", x["cpg_path"], "", "", "white"]); w.writerow([f"q49_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
print(fo, "行", 2 * len(out), hashlib.sha256(open(fo, "rb").read()).hexdigest())
