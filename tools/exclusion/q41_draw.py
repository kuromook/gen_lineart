"""Q41 30行の抽選(登録 Q41)。母集団 data/q41/q41_population_20261210.csv、墨 > 200。種 20261211。出力 data/q41/q41_draw30_20261210.csv"""
import csv, random, collections, hashlib
P = [r for r in csv.DictReader(open("data/q41/q41_population_20261210.csv"))]
drop = collections.Counter()
cs = {r["page_path"]: r for r in csv.DictReader(open("../lineart-census/data/census_full/content_same_pages_v1_20261210.csv"))}
R = []
for r in P:
    if int(r["ink_in"]) <= 200: drop["墨 ≤ 200"] += 1; continue
    R.append(r)
# 中身が同じ頁の組が両方入るなら新しい方を残す
grp = collections.defaultdict(set)
for r in R:
    c = cs.get(r["page_path"])
    if c and c["bytes_differ"] == "1": grp[c["content_group"]].add(r["page_path"])
old = {p for g, ps in grp.items() if len(ps) > 1 for p in ps if cs[p]["newest_in_group"] != "1"}
n0 = len(R); R = [r for r in R if r["page_path"] not in old]; drop["中身が同じ頁の古い方"] += n0 - len(R)
print("中身が同じ頁の組(両方入る)", {g: sorted(ps) for g, ps in grp.items() if len(ps) > 1})
nk = collections.Counter((r["page_path"], r["layer_id"]) for r in R)
for r in R: r["n_ink_panels"] = nk[(r["page_path"], r["layer_id"])]
rng = random.Random(20261211)
G = [("S", lambda r: r["n_ink_panels"] == 1, 4),
     ("E", lambda r: r["n_ink_panels"] > 1 and r["layer_label"] == "効果線", 10),
     ("K", lambda r: r["n_ink_panels"] > 1 and r["layer_label"] == "描き文字・動きの線", 10),
     ("B", lambda r: r["n_ink_panels"] > 1 and r["layer_label"] == "黒消し", 3),
     ("O", lambda r: r["n_ink_panels"] > 1 and r["layer_label"] == "その他", 3)]
used_layer = set(); per_work = collections.Counter(); out = []
for g, f, n in G:
    C = [r for r in R if f(r)]; rng.shuffle(C)
    print(g, "候補 層×コマ", len(C), "層", len({(r['page_path'], r['layer_id']) for r in C}))
    got = 0
    for cap in (1, 2):
        for r in C:
            if got == n: break
            k = (r["page_path"], r["layer_id"])
            if k in used_layer or per_work[r["work"]] >= cap: continue
            used_layer.add(k); per_work[r["work"]] += 1; got += 1; out.append(dict(r, group=g))
    print("  引いた", got)
for i, r in enumerate(out, 1): r["q"] = f"q41_{i:02d}"
cols = ["q", "group"] + [k for k in out[0] if k not in ("q", "group")]
fn = "data/q41/q41_draw30_20261210.csv"
with open(fn, "w", newline="") as f: w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(out)
print("落とした:", dict(drop), "行", len(out), "作品", len(per_work), "2020〜", sum(r["year_label"][:4] >= "2020" for r in out))
print(dict(collections.Counter((r["group"], r["layer_label"]) for r in out)))
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
