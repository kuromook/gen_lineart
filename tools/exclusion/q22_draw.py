"""Q22(登録 doc/q22_r2_broaden_name_candidate_pages_registration_20261123.md)の母集団146頁・画の発注一覧・聞く20頁。
出力: outbox/q22_pages_images_order_20261124.csv(発注)/ data/frames/q22_pop_20261124.csv(控え、hear 列 = 聞く20頁)"""
import csv, collections, glob, random
D = "data/census/"
pop = {r["page_path"]: r for r in csv.DictReader(open(D + "q12_pages_manga_illust_20261122.csv")) if r["in_q12"] == "1"}
L = collections.defaultdict(list)
for r in csv.DictReader(open(D + "q_frame_likeness_layers_20261121.csv")):
    if r["set"] == "main" and r["page_path"] in pop and r["cand_cls"] == "名前の候補(コマN・枠型)": L[r["page_path"]].append(r)
cp = {r["page_path"]: r for r in csv.DictReader(open(D + "page_file_copies_20261123.csv"))}
used = set()
for f in glob.glob("data/frames/q*_draw*.csv"):
    for r in csv.DictReader(open(f)): used.add(r.get("page_path"))
drop = collections.Counter(); keep = []
for p in sorted(pop):
    n = len(L[p])
    if n == 0: drop["候補なし"] += 1; continue
    if n > 1: drop["候補2枚以上"] += 1; continue
    if p in used: drop["既に聞いた"] += 1; continue
    g = cp.get(p)
    if g and g["copy_group"] and g["earliest_in_group"] != "1": drop["写し(早い方でない)"] += 1; continue
    keep.append(p)
print("母集団", len(pop), "落とした", dict(drop), "残る", len(keep))
assert len(keep) == 146
by = collections.defaultdict(list)
for p in keep: by[pop[p]["year_label"]].append(p)
quota = {y: max(1, round(20 * len(v) / len(keep))) for y, v in by.items()}
while sum(quota.values()) > 20: quota[max(quota, key=lambda y: quota[y])] -= 1
while sum(quota.values()) < 20: quota[max(by, key=lambda y: len(by[y]) - quota[y])] += 1
rnd = random.Random(20261123); hear = set(); usedw = collections.Counter()
for y in sorted(by):
    ps = by[y][:]; rnd.shuffle(ps); out = []
    for _ in range(quota[y]):
        ps.sort(key=lambda p: usedw[pop[p]["work_dir"]]); p = ps.pop(0); out.append(p); usedw[pop[p]["work_dir"]] += 1
    hear |= set(out)
print("札ごと 頁 / 聞く:", {y: (len(by[y]), quota[y]) for y in sorted(by)}, "聞く作品フォルダー", len({pop[p]['work_dir'] for p in hear}))
with open("outbox/q22_pages_images_order_20261124.csv", "w", newline="") as f, open("data/frames/q22_pop_20261124.csv", "w", newline="") as g:
    w = csv.writer(f); w.writerow(["q", "kind", "page_path", "layer_id", "rank_above_paper"])
    v = csv.writer(g); v.writerow(["q", "page_path", "work_dir", "year_label", "layer_id", "has_line_layer_with_px", "hear"])
    for i, p in enumerate(keep, 1):
        q = f"q22_{i:03d}"; l = L[p][0]
        w.writerow([q, "page", p, "", ""]); w.writerow([q, "layer", p, l["layer_id"], l["rank_above_paper"]])
        v.writerow([q, p, pop[p]["work_dir"], pop[p]["year_label"], l["layer_id"], pop[p]["has_line_layer_with_px"], int(p in hear)])
