"""Q37 追補3: X を 30行に(追補1 の X 6行 + 24行)。出力 data/q35/q37_draw_x30_20261208.csv(no 1〜6 は追補1 の q37_25〜30)"""
import csv, collections, random
exec(open("tools/exclusion/q37_draw.py").read().split("pop = [r for r in csv.DictReader")[0].replace("print(", "(lambda *a, **k: None)("))
E = {"縦", "横", "横短", "縦短", "二本消し", "三本消し", "keshi"}
asked = {(r["page_path"], r["layer_id"]) for f in ["data/q35/q35_draw20_20261206.csv", "data/q35/q36_draw30_20261207.csv"] for r in csv.DictReader(open(f))}
prev = [r for r in csv.DictReader(open("data/q35/q37_draw30_20261208.csv")) if r["group"] == "X"]
pk = {(r["page_path"], r["layer_id"]) for r in prev}
xc = [k for k in body if K2(k) and body[k]["group"] == "その他" and k not in asked]
xc = [(k, name(k)) for k in xc]; xc = [(k, n) for k, n in xc if n not in E]
print("X の母集団", len(xc), "/ 前方一致にも当たらない", sum(not NM(n) for _, n in xc))
wk = lambda pp: "\\".join(pp.split("\\")[:4])
used = collections.Counter(wk(r["page_path"]) for r in prev); pages = {r["page_path"] for r in prev}
cand = sorted([x for x in xc if x[0] not in pk]); rnd = random.Random(20261209); rnd.shuffle(cand); add = []
for lim in (1, 2, 3, 4):
    for k, n in cand:
        if len(add) >= 24: break
        if (k, n) in add or used[wk(k[0])] >= lim or k[0] in pages: continue
        add.append((k, n)); used[wk(k[0])] += 1; pages.add(k[0])
print("足した", len(add), "/ 作品", len({wk(k[0]) for k, _ in add} | {wk(r["page_path"]) for r in prev}))
with open("data/q35/q37_draw_x30_20261208.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["no", "q", "page_path", "layer_id", "layer_name", "year", "work", "page_frac", "pure_black"])
    for i, r in enumerate(prev, 1):
        w.writerow([i, f"q37_{int(r['row']):02d}", r["page_path"], r["layer_id"], r["layer_name"], r["year"], r["work"], r["page_frac"], r["pure_black"]])
    for i, (k, n) in enumerate(add, len(prev) + 1):
        w.writerow([i, f"q37x_{i:02d}", k[0], k[1], n, year(k[0]), k[0].split("\\")[3], round(frac[k], 5), body[k]["pb"]])
print(collections.Counter(n.rstrip("0123456789 ") for k, n in add).most_common(12))
