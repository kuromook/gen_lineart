"""Q34 の前に母集団の大きさだけ見る(作者の答えは見ない)。KS の当たる層を、Q32 の5作品の内外で数える。"""
import csv, collections
src = open("tools/exclusion/q32_draw.py").read().split("rnd = random.Random(20261128)")[0]
exec(src)
asked = set()
for f in ("data/q31/q32_draw20_20261128.csv", "data/q31/q33_kc_ruling_20261128.csv"):
    asked |= {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(f))}
FIVE = {"ako7", "ako8", "ako9", "ben", "succor"}
c = collections.Counter(); ws = collections.defaultdict(collections.Counter)
for g in G:
    for k, p in G[g]:
        if k in asked: c["asked"] += 1; continue
        if p.get("earliest_in_copy_group") == "0": c["copy_late"] += 1; continue
        w = p.get("work_dir").split("\\")[-1]; inside = w in FIVE
        key = ("KS1" if feat[k]["KS"] else "KS0") + ("_in5" if inside else "_out5") + "_" + g
        c[key] += 1
        if feat[k]["KS"] and not inside: ws[g][(w, p.get("year_label"))] += 1
for k in sorted(c): print(k, c[k])
for g in ws: print(g, dict(ws[g]))
print("\n## 写しの遅い方・答えた層の KS")
cc = collections.Counter()
for g in G:
    for k, p in G[g]:
        if not feat[k]["KS"]: continue
        cc[("asked" if k in asked else ("copy_late" if p.get("earliest_in_copy_group") == "0" else "rest"), p.get("work_dir").split("\\")[-1] in FIVE)] += 1
print(dict(cc))
q31u = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q31/q31_draw20_20261127.csv"))}
print("Q31 の20行の KS 1:", sum(1 for k in q31u if feat.get(k, {}).get("KS")), "/ 全体の KS 1(落とす前):", sum(1 for f in feat.values() if f["KS"]))
