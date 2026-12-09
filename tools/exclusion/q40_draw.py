"""Q40(doc/q40_effect_lines_straight_pureblack_band_registration_20261210.md): IC2・母集団・30行(A 20 / B 5 / C 5)。
q34_draw.py の読み込みと落とし方を共有し、Q34 で聞いた行を足して落とす。落とした層は理由別に印字(規律9)。"""
import csv, collections, random, json, hashlib
exec(open("tools/exclusion/q34_draw.py").read().split("late = lambda p")[0])
print("\n## Q40")
q34 = list(csv.DictReader(open("data/q31/q34_draw20_20261129.csv")))
q34k = {(r["page_path"], r["layer_id"]) for r in q34}
EB = lambda k: (feat[k]["lstr"] or 0) >= .97 and .10 <= (feat[k]["pb"] or 0) < .95
ans = {}
for l in open("data/frames/q34_hearing/q34_effect_vs_kakimoji_20261129_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a["label"]
arm = {(r["page_path"], str(r["layer_id"])): r["id"] for r in json.load(open("data/frames/q34_hearing/arm_log.json"))}
print("IC2(見た後の線、点検): Q34 の H 8行")
for r in q34:
    if r["group"] != "H": continue
    k = (r["page_path"], r["layer_id"]); print(f"  純黒 {feat[k]['pb']} EB {int(EB(k))} 作者 {ans[arm[k]]}")
H = [(k, p) for k, p in P["H"] if k not in q34k]
print("H", len(P["H"]), "→ Q34 で聞いた行を落として", len(H), "(落とした", len(P["H"]) - len(H), ")")
pb = lambda k: feat[k]["pb"] or 0
A = [x for x in H if EB(x[0])]; B = [x for x in H if pb(x[0]) >= .95]; Cc = [x for x in H if pb(x[0]) < .10]
for g, L in [("A", A), ("B", B), ("C", Cc)]: print(g, len(L), "作品", len({p.get("work_dir") for _, p in L}), "2020〜", sum(p.get("year_label", "") >= "2020" for _, p in L))
rnd = random.Random(20261210); used = collections.Counter(); out = []
def pick(pool, m, g):
    c = sorted(pool, key=lambda x: x[0]); rnd.shuffle(c); got = []
    for cap in (1, 2):
        for x in c:
            if len(got) >= m: break
            if x in [o[1:] for o in got] or used[x[1].get("work_dir")] >= cap: continue
            got.append((g,) + x); used[x[1].get("work_dir")] += 1
    if len(got) < m: print(f"  {g}: {m} 行に届かない({len(got)})")
    out.extend(got)
pick(A, 20, "A"); pick(B, 5, "B"); pick(Cc, 5, "C")
fn = "data/q40/q40_draw30_20261210.csv"
with open(fn, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["q", "group", "page_path", "layer_id", "layer_name", "year_label", "work_dir", "pure_black", "layer_straight", "n_seg"])
    for i, (g, k, p) in enumerate(out, 1):
        ft = feat[k]; w.writerow([f"q40_{i:02d}", g, k[0], k[1], p.get("layer_name"), p.get("year_label"), p.get("work_dir"), ft["pb"], ft["lstr"], ft["nseg"]])
print("30行:", dict(collections.Counter(o[0] for o in out)), "作品", len({o[2].get('work_dir') for o in out}), "頁", len({o[1][0] for o in out}), "2020〜", sum(o[2].get('year_label', '') >= '2020' for o in out))
for g in "ABC": print(" ", g, sorted(o[2].get("year_label") for o in out if o[0] == g))
print(fn, "sha256", hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
