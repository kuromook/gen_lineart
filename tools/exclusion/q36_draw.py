"""Q36(doc/q36_kuro_keshi_small_rect_union_registration_20261207.md): IC2・母集団・30行(A 20(新 8)/ B 4 / C 3 / D 3)。
Q35 の器具の読み込みを共有(q35_draw.py の「# 20行」より前)。Q35 の20行を落とす。落とした数は理由別に印字(規律9)。"""
import csv, collections, random, re, json
src = open("tools/exclusion/q35_draw.py").read().split("# 20行")[0]
exec(src)
import duckdb
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
def name(k):
    r = con.execute("select name from layers where page_path=? and layer_id=?", [k[0], int(k[1])]).fetchone()
    return r[0] if r else ""
frac = {k: body[k]["nd"] / int(gs[k]["canvas_px"]) for k in body}
K2 = lambda k: body[k]["KS"] and frac[k] < .02
NM = re.compile(r"消し|縦|横")

print("\n## IC2(Q35 の S 13行。見た後の線、点検)")
ans = {}
for l in open("data/frames/q35_hearing/q35_kuro_keshi_outside_names_20261207_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
for r in json.load(open("data/frames/q35_hearing/arm_log.json")):
    if r["group"] != "S": continue
    k = (r["page_path"], str(r["layer_id"]))
    print(f"  {r['id']} 作者 {ans[r['id']]['label']:6} K2 {int(K2(k))} 頁比 {frac[k]:.4f}")

drawn = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q35/q35_draw20_20261206.csv"))}
pop = {k: f for k, f in body.items() if k not in drawn}
print("\n## 母集団: 本体", len(body), "→ Q35 の20行を落として", len(pop), "(落とした", len(body) - len(pop), ")")
oth = lambda k: pop[k]["group"] == "その他"
G = {"A新": [k for k in pop if K2(k) and oth(k) and era(k[0]).startswith("新")],
     "A旧": [k for k in pop if K2(k) and oth(k) and not era(k[0]).startswith("新")],
     "B新": [k for k in pop if pop[k]["KS"] and frac[k] >= .02 and oth(k) and era(k[0]).startswith("新")],
     "B旧": [k for k in pop if pop[k]["KS"] and frac[k] >= .02 and oth(k) and not era(k[0]).startswith("新")],
     "C": [k for k in pop if K2(k) and not oth(k)],
     "D": [k for k in pop if not pop[k]["KS"] and pop[k]["KR"] and frac[k] < .02 and oth(k)]}
for g, v in G.items(): print(f"  {g}: {len(v)}層・作品 {len({work(k[0]) for k in v})}")

rnd = random.Random(20261207); used_w = collections.Counter()
def pick(cands, n, cap_five=None):
    cands = sorted(cands); rnd.shuffle(cands); out = []
    for lim in (1, 2):
        for k in cands:
            if len(out) >= n: break
            if k in out or used_w[work(k[0])] >= lim: continue
            if cap_five is not None and five(k[0]) and sum(five(x[0]) for x in out) >= cap_five: continue
            out.append(k); used_w[work(k[0])] += 1
    return out
A = pick(G["A新"], 8, cap_five=2)
A += pick(G["A旧"], 20 - len(A), cap_five=2 - sum(five(k[0]) for k in A))
B = pick(G["B新"], 2) + pick(G["B旧"], 2)
C = pick(G["C"], 3); D = pick(G["D"], 3)
rows = [("A", k) for k in A] + [("B", k) for k in B] + [("C", k) for k in C] + [("D", k) for k in D]
print(f"\n## 30行: A {len(A)}(新 {sum(era(k[0]).startswith('新') for k in A)}・5作品 {sum(five(k[0]) for k in A)})/ B {len(B)} / C {len(C)} / D {len(D)} / 作品 {len({work(k[0]) for _, k in rows})} / 頁 {len({k[0] for _, k in rows})}")
with open("data/q35/q36_draw30_20261207.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year", "era", "work", "five_works", "name_group", "KS", "KR", "K2", "page_frac", "pure_black", "n_rect", "n_drawn", "name_arm"])
    for i, (g, k) in enumerate(rows, 1):
        ft = pop[k]; nm = name(k)
        w.writerow([i, g, k[0], k[1], nm, year(k[0]), era(k[0]), k[0].split("\\")[3], int(five(k[0])), ft["group"], ft["KS"], ft["KR"], int(K2(k)), round(frac[k], 5), ft["pb"], ft["nrect"], ft["nd"], int(bool(NM.search(nm or "")))])
        print(f"  {i:2d} {g} {year(k[0]):6s} 頁比 {frac[k]:.4f} 純黒 {ft['pb']} 長方形 {ft['nrect']} 名前の腕 {int(bool(NM.search(nm or '')))}")
