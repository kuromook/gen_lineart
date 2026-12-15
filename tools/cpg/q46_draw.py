"""Q46 30行: 層 3つ(A 名前「描き文字」/ B フォルダー直下の 黒文字・白文字 / C フォルダー直下のその他の名前)から各10行。
各層で1作品(年 × 作品)≤ 2、全体で1作品 ≤ 3。同じ頁は1行(.cpg の頁フォルダー名の末尾2つ・層番号・画素が同じ組は1候補、Q45 追補3 と同じ)。種 20261215。
出力 data/cpg/q46_draw30_20261215.csv / 画の一覧 outbox/q46_draw30_images_order_20261215.csv"""
import csv, collections, hashlib, random
P = list(csv.DictReader(open("data/cpg/q46_population_keys_20261215.csv", encoding="utf-8")))
st = lambda x: "A" if x["name"] == "描き文字" else ("B" if x["name"] in ("黒文字", "白文字") else "C")
W = lambda x: x["year"] + "/" + x["work"]
sig = lambda x: (tuple(x["cpg_path"].split("\\")[-3:-1]), x["index"], x["n_px_canvas"])
print("層ごとの母集団", dict(collections.Counter(st(x) for x in P)), "/ C の名前", collections.Counter(x["name"] for x in P if st(x) == "C").most_common(8))
rnd = random.Random(20261215); used_w = collections.Counter(); used_sig = set(); used_page = set(); out = []; skip = collections.Counter()
for S in "ABC":
    c = sorted((x for x in P if st(x) == S), key=lambda x: (x["cpg_path"], int(x["index"]))); rnd.shuffle(c); n = 0; ws = collections.Counter()
    for x in c:
        if n >= 10: break
        if sig(x) in used_sig: skip[S, "同じ頁の組"] += 1; continue
        if x["cpg_path"] in used_page: skip[S, "同じ頁から2行目"] += 1; continue
        if ws[W(x)] >= 2: skip[S, "層で1作品 ≤ 2"] += 1; continue
        if used_w[W(x)] >= 3: skip[S, "全体で1作品 ≤ 3"] += 1; continue
        out.append(dict(stratum=S, **x)); n += 1; ws[W(x)] += 1; used_w[W(x)] += 1; used_sig.add(sig(x)); used_page.add(x["cpg_path"])
print("引くときに飛ばした(層, 理由):", dict(skip))
for S in "ABC":
    o = [x for x in out if x["stratum"] == S]
    print(f"{S}: {len(o)} 行 / 作品 {len({W(x) for x in o})} / 年 {sorted(collections.Counter(x['year'] for x in o).items())} / 名前 {dict(collections.Counter(x['name'] for x in o))} / 非表示 {sum(x['hidden_self_or_ancestor'] == '1' for x in o)} / 白 > 0 {sum(int(x['n_white']) > 0 for x in o)}")
fn = "data/cpg/q46_draw30_20261215.csv"
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
# 画の一覧(census へ。頁の合成画 + 層だけの画 灰 128 の地。行の q は中立)
fo = "outbox/q46_draw30_images_order_20261215.csv"
with open(fo, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"])
    for i, x in enumerate(out, 1):
        w.writerow([f"q46_{i:02d}", "page", x["cpg_path"], "", "", "white"]); w.writerow([f"q46_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
print(fo, "行", 2 * len(out), hashlib.sha256(open(fo, "rb").read()).hexdigest()[:16])
