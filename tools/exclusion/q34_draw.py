"""Q34(doc/q34_effect_name_straightness_effect_vs_kakimoji_registration_20261129.md): IC2・母集団・20行(H 8 / L 6 / P 6)。
q32_draw.py の読み込みと落とし方を共有し、作者の答えの表(census 83行)と Q31〜Q33 で引いた層を足して落とす。落とした層は理由別に印字(規律9)。"""
import csv, collections, random
src = open("tools/exclusion/q32_draw.py").read().split("rnd = random.Random(20261128)")[0]
exec(src)
lab = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/census/q_effect_author_labels_20261128.csv"))}
drawn = set()
for f_ in ("data/q31/q31_draw20_20261127.csv", "data/q31/q32_draw20_20261128.csv", "data/q31/q33_kc_ruling_20261128.csv"):
    drawn |= {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(f_))}
def ES(k):
    s = feat[k]["lstr"]
    return None if s is None else ("効果線" if s >= .97 else "描き文字・動きの線")
print("\n## Q34 IC2 既知のセル(見た後の線 —— 器具の点検)")
for cls in ("効果線", "描き文字・動きの線"):
    ks_ = [k for k, r in lab.items() if r["label_source"] == "作者" and r["author_class_v2"] == cls and af3.get(k) == "0"]
    print(f"  作者 {cls} × AF3 0: {len(ks_)} → ES", dict(collections.Counter(ES(k) if k in feat else "読めない" for k in ks_)))
d = collections.Counter(); P = collections.defaultdict(list)
for g in G:
    for k, p in G[g]:
        if af3[k] != "0": d["AF3 1"] += 1; continue
        if feat[k]["KS"]: d["KS 1"] += 1; continue
        if k in lab: d["作者の札が在る"] += 1; continue
        if k in drawn: d["Q31〜Q33 で引いた"] += 1; continue
        if p.get("earliest_in_copy_group") == "0": d["写しの遅い方"] += 1; continue
        s = feat[k]["lstr"]; pb = feat[k]["pb"] or 0
        if s is None: d["直線の列なし"] += 1; continue
        P["H" if s >= .97 else ("L" if pb >= .5 else "P")].append((k, p))
print("  落とした", dict(d))
for g in "HLP": print(f"母集団 {g} {len(P[g])}(作品フォルダー {len({p.get('work_dir') for _, p in P[g]})})")
late = lambda p: p.get("year_label", "") >= "2023b"
y1617 = lambda p: p.get("year_label") in ("2016", "2017")
rnd = random.Random(20261129); used_w = collections.Counter(); used_y = collections.Counter(); out = []
def pick(pool, m, g):
    c = [x for x in pool if x[0] not in {o[1] for o in out}]; rnd.shuffle(c); got = []
    for cap in (1, 2):
        while len(got) < m:
            ok = [j for j in range(len(c)) if used_w[c[j][1].get("work_dir")] < cap]
            if not ok: break
            i = min(ok, key=lambda j: (used_w[c[j][1].get("work_dir")], used_y[c[j][1].get("year_label")], j))
            k, p = c.pop(i); got.append((g, k, p)); used_w[p.get("work_dir")] += 1; used_y[p.get("year_label")] += 1
    if len(got) < m: print(f"  {g}: {m} 行に届かない({len(got)})")
    out.extend(got)
# 2023b 以降を 1行(H から、無ければ L、P)
for g in "HLP":
    pool = [x for x in P[g] if late(x[1])]
    if pool: pick(pool, 1, g); break
nH = sum(1 for o in out if o[0] == "H"); nL = sum(1 for o in out if o[0] == "L"); nP = sum(1 for o in out if o[0] == "P")
pick([x for x in P["P"] if y1617(x[1])], max(0, 4 - nP), "P")
pick(P["P"], 6 - sum(1 for o in out if o[0] == "P"), "P")
pick(P["H"], 8 - nH, "H"); pick(P["L"], 6 - nL, "L")
out.sort(key=lambda o: "HLP".index(o[0]))
with open("data/q31/q34_draw20_20261129.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year_label", "work_dir", "AF3", "KS", "pure_black", "layer_straight", "n_seg"])
    for i, (g, k, p) in enumerate(out, 1):
        ft = feat[k]; w.writerow([i, g, k[0], k[1], p.get("layer_name"), p.get("year_label"), p.get("work_dir"), af3[k], ft["KS"], ft["pb"], ft["lstr"], ft["nseg"]])
print("20行:", dict(collections.Counter(g for g, _, _ in out)), "作品フォルダー", len({p.get('work_dir') for _, _, p in out}), "頁", len({k[0] for _, k, _ in out}), "札", len({p.get('year_label') for _, _, p in out}))
for g in "HLP": print(" ", g, sorted(p.get("year_label") for gg, _, p in out if gg == g))
