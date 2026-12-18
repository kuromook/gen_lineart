"""Q50 便の頁を引く(登録 doc/q50_cpg_page_ruling_ui_plan_20261218.md)。機械の札の表から頁を一様に(種 = 20261227 + 便の番号)、
1便で1作品 1頁、前の便で引いた頁は引かない、頁の層は全部入れる、層の合計が 30 を超える頁は飛ばす(数を印字)、合計 >= 27 で止める。
使い方: q50_batch.py <便の番号>。出力 data/cpg/q50_b<NN>_layers_20261218.csv / 画の一覧 outbox/q50_b<NN>_images_order_20261218.csv"""
import csv, collections, hashlib, random, sys, glob
B = int(sys.argv[1]); tag = f"b{B:02d}"
M = list(csv.DictReader(open("data/cpg/q50_machine_labels_20261218.csv", encoding="utf-8")))
pg = collections.defaultdict(list)
n_bt = collections.Counter()
for x in M:
    if B >= 3 and x["machine_label"] == "背面処理トーン": n_bt[x["machine_source"]] += 1; continue  # 追補3: 便3から背面処理の層は聞かない(ユーザー 12-18「背面処理の層は聞かない」)
    pg[x["cpg_path"]].append(x)
print("聞かない背面処理の層(機械の札の表の全体、出所ごと):", dict(n_bt))
done = set()
for f in glob.glob("data/cpg/q50_b*_layers_20261218.csv"):
    if f"q50_{tag}_" not in f: done |= {r["cpg_path"] for r in csv.DictReader(open(f, encoding="utf-8"))}
pages = sorted(p for p in pg if p not in done); random.Random(20261227 + B).shuffle(pages)
W = lambda p: tuple(p.split("\\")[2:4])
out = []; used_w = set(); skip = collections.Counter()
for p in pages:
    if len(out) >= 27: break
    L = sorted(pg[p], key=lambda x: int(x["index"]))
    if W(p) in used_w: skip["1便で1作品 1頁"] += 1; continue
    if len(L) > 30: skip["頁の層 > 30"] += 1; continue
    if len(out) + len(L) > 30: skip["入れると 30 を超える"] += 1; continue
    out += L; used_w.add(W(p))
print(f"便 {tag}: 前の便の頁 {len(done)} を除いた {len(pages)} 頁から / 飛ばした {dict(skip)}")
print(f"層 {len(out)} / 頁 {len({x['cpg_path'] for x in out})} / 年 {sorted(collections.Counter(x['year'] for x in out).items())} / 非表示 {sum(int(x['hidden_self_or_ancestor']) for x in out)}")
print("機械の札 × 出所:", sorted(collections.Counter((x["machine_label"], x["machine_source"]) for x in out).items()))
fn = f"data/cpg/q50_{tag}_layers_20261218.csv"
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
fo = f"outbox/q50_{tag}_images_order_20261218.csv"
with open(fo, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"]); seen = set()
    for i, x in enumerate(out, 1):
        if x["cpg_path"] not in seen: w.writerow([f"q50{tag}_p{len(seen)+1:02d}", "page", x["cpg_path"], "", "", "white"]); seen.add(x["cpg_path"])
        w.writerow([f"q50{tag}_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
n = sum(1 for _ in open(fo)) - 1
print(fo, "行", n, hashlib.sha256(open(fo, "rb").read()).hexdigest())
