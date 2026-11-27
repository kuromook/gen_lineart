"""Q33: KC の当たる層の残り(Q32 の20行を除く)を作者の裁定へ。2便(20行 + 残り)に分ける。落とした層は理由別に印字(規律9)。"""
import csv, collections, random
src = open("tools/exclusion/q32_draw.py").read().split("rnd = random.Random(20261128)")[0]
exec(src)
q32used = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q31/q32_draw20_20261128.csv"))}
d3 = collections.Counter(); keep = []
for k, p in G["C"]:
    if k in q32used: d3["Q32 の20行"] += 1; continue
    if p.get("earliest_in_copy_group") == "0": d3["写しの遅い方"] += 1; continue
    keep.append((k, p))
print("\n## Q33 落とした", dict(d3), "残り", len(keep))
print("作品フォルダー", collections.Counter(p.get("work_dir").split("\\")[-1] for _, p in keep))
rnd = random.Random(20261129); rnd.shuffle(keep)
# 1便 20行: 作品フォルダーを順に回して散らす
byw = collections.defaultdict(list)
for k, p in keep: byw[p.get("work_dir")].append((k, p))
order = []
while any(byw.values()):
    for w in sorted(byw):
        if byw[w]: order.append(byw[w].pop(0))
with open("data/q31/q33_kc_ruling_20261128.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "batch", "page_path", "layer_id", "layer_name", "year_label", "work_dir", "KC", "KS", "pure_black", "n_rect", "layer_straight"])
    for i, (k, p) in enumerate(order, 1):
        ft = feat[k]; w.writerow([i, 1 if i <= 20 else 2, k[0], k[1], p.get("layer_name"), p.get("year_label"), p.get("work_dir"), ft["KC"], ft["KS"], ft["pb"], ft["nrect"], ft["lstr"]])
b1 = order[:20]
print("1便", len(b1), collections.Counter(p.get("work_dir").split("\\")[-1] for _, p in b1), "頁", len({k[0] for k, _ in b1}), "KS 1", sum(feat[k]["KS"] for k, _ in b1))
print("2便", len(order) - 20, "KS 1", sum(feat[k]["KS"] for k, _ in order[20:]))
