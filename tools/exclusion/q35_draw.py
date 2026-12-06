"""Q35(doc/q35_kuro_keshi_outside_effect_names_registration_20261129.md): IC2・母集団・KS′ の数・20行(S 14 / N 3 / M 3)。
落とした層は理由別に印字(規律9)。打ち切りの 312層は外して group・作品・時期ごとに印字(追補2)。
定数は Q31 のまま(isrect: 穴 0・直線 ≥ .95・平行 ≥ .90・幅 ≥ 15 / KS′: 長方形の和の面積 / 描いた画素 ≥ .8 / KR: 純黒 ≥ .9 かつ 長方形 ≥ 1)。
出力: data/q35/q35_draw20_20261206.csv
"""
import csv, collections, glob, random
import duckdb

D = "data/q35/q35_20261206/"
key = lambda r: (r["page_path"], str(r["layer_id"]))
def load(pat):
    out = []
    for f in sorted(glob.glob(D + pat)): out += list(csv.DictReader(open(f)))
    return out
bar = {key(r): r for r in load("q35_bar_layers_p*.csv")}
gs = {key(r): r for r in load("q35_greystats_layers_p*.csv")}
comps = collections.defaultdict(list)
for c in load("q35_bar_components_p*.csv"): comps[key(c)].append(c)
print("層の表", len(bar), len(gs), "/ 成分の行", sum(len(v) for v in comps.values()))

def isrect(c):
    return (int(c["n_holes"]) == 0 and float(c["straight_frac"] or 0) >= 0.95
            and float(c["par_frac"] or 0) >= 0.90 and float(c["w_par_med"] or 0) >= 15)

def year(pp): return pp.split("\\")[2]
def work(pp): return "\\".join(pp.split("\\")[:4])
FIVE = {"ako7", "ako8", "ako9", "ben", "succor"}
def five(pp): return pp.split("\\")[3] in FIVE
def era(pp): return "新 2020〜" if year(pp) >= "2020" else "旧 〜2019b"

feat, drop, tout = {}, collections.Counter(), []
for k, b in bar.items():
    g = gs[k]
    if b["render_status"] != "描いた": drop["黒消しの列 " + b["render_status"]] += 1; tout.append(b); continue
    if g["render_status"] != "描いた" or int(g["n_drawn"] or 0) == 0: drop["greystats 描いていない"] += 1; continue
    nd = int(g["n_drawn"]); rc = [c for c in comps.get(k, []) if isrect(c)]
    pb = int(g["n_pure_black"]) / nd
    feat[k] = dict(group=b["group"], pb=round(pb, 3), nrect=len(rc), rshare=round(sum(int(c["area"]) for c in rc) / nd, 3),
                   KS=int(sum(int(c["area"]) for c in rc) / nd >= .8), KR=int(pb >= .9 and len(rc) >= 1), nd=nd)
print("落とした(理由別)", dict(drop))
print("\n## 打ち切り 312層(外した。追補2)")
print("  group", dict(collections.Counter(t["group"] for t in tout)))
print("  時期", sorted(collections.Counter(year(t["page_path"]) for t in tout).items()))
print("  5作品の中", sum(five(t["page_path"]) for t in tout), "/ 作品数", len({work(t["page_path"]) for t in tout}))

print("\n## IC2(期待は Q33 の札の表の KS)")
ok = 0
exp = list(csv.DictReader(open("data/q35/q35_ic2_expected_20261129.csv")))
for r in exp:
    f = feat.get(key(r)); got = f and f["KS"]
    ok += str(got) == r["KS_expected"]
    print("  ", r["page_path"].split("\\")[2:4], r["layer_id"], "期待", r["KS_expected"], "得た", got, f and f["rshare"])
print(f"  IC2 {ok}/{len(exp)} 一致")
icr = list(csv.DictReader(open(D + "q35_icr_synthetic_20261206.csv")))
print("  IC-R の行", len(icr), "(抽出側の申告: Q2 の final_icr.csv とバイト単位で同じ)")

body = {k: f for k, f in feat.items() if f["group"] != "IC2"}
print("\n## KS′ の数(IC2 を除く本体、描けた", len(body), ")")
for grp_ in ("その他", "線画・下絵・ラフ"):
    for side in (False, True):
        s = [k for k, f in body.items() if f["group"] == grp_ and five(k[0]) == side]
        print(f"  {grp_} / {'5作品の中' if side else '5作品の外'}: 層 {len(s)} / KS′ 1 {sum(body[k]['KS'] for k in s)} / KR 1 {sum(body[k]['KR'] for k in s)} / KS′0∧KR1 {sum(1 for k in s if body[k]['KR'] and not body[k]['KS'])}")
ks1 = [k for k, f in body.items() if f["KS"]]
print("  KS′ 1 の時期", sorted(collections.Counter(year(k[0]) for k in ks1).items()))
print("  KS′ 1 の作品", len({work(k[0]) for k in ks1}), collections.Counter(k[0].split("\\")[3] for k in ks1).most_common(15))

# 20行
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
def name(k):
    r = con.execute("select name from layers where page_path=? and layer_id=?", [k[0], int(k[1])]).fetchone()
    return r[0] if r else None
rnd = random.Random(20261130)
used_w = collections.Counter()
def pick(cands, n, cap_five=None):
    cands = sorted(cands); rnd.shuffle(cands); out = []
    for lim in (1, 2):
        for k in cands:
            if len(out) >= n: break
            if k in out or used_w[work(k[0])] >= lim: continue
            if cap_five is not None and five(k[0]) and sum(five(x[0]) for x in out) >= cap_five: continue
            out.append(k); used_w[work(k[0])] += 1
    return out
S_out = [k for k in ks1 if body[k]["group"] == "その他" and not five(k[0])]
S_in = [k for k in ks1 if body[k]["group"] == "その他" and five(k[0])]
S = pick(S_out, 14)
S += pick(S_in, min(4, 14 - len(S)))
N = pick([k for k in ks1 if body[k]["group"] == "線画・下絵・ラフ"], 3 + (14 - len(S)))
M = pick([k for k, f in body.items() if f["KR"] and not f["KS"]], 20 - len(S) - len(N))
print(f"\n## 20行: S {len(S)}(5作品の外 {sum(not five(k[0]) for k in S)})/ N {len(N)} / M {len(M)}")
rows = [("S", k) for k in S] + [("N", k) for k in N] + [("M", k) for k in M]
with open("data/q35/q35_draw20_20261206.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year", "era", "work", "five_works", "name_group", "KS", "KR", "rshare", "pure_black", "n_rect", "n_drawn"])
    for i, (g, k) in enumerate(rows, 1):
        ft = body[k]
        w.writerow([i, g, k[0], k[1], name(k), year(k[0]), era(k[0]), k[0].split("\\")[3], int(five(k[0])), ft["group"], ft["KS"], ft["KR"], ft["rshare"], ft["pb"], ft["nrect"], ft["nd"]])
        print(f"  {i:2d} {g} {year(k[0]):6s} 5作品{int(five(k[0]))} rshare {ft['rshare']} 純黒 {ft['pb']} 長方形 {ft['nrect']} 画素 {ft['nd']}")

print("\n## 報告(KS′ 1 の大きさ。答えを見る前、棒ではない)")
cpx = {k: int(gs[k]["canvas_px"]) for k in ks1}
b = collections.Counter("≥50%頁" if body[k]["nd"] / cpx[k] >= .5 else ("2〜50%" if body[k]["nd"] / cpx[k] >= .02 else "<2%") for k in ks1)
print("  KS′ 1 の描いた画素 / 頁", dict(b), "/ 長方形 1つだけ", sum(body[k]["nrect"] == 1 for k in ks1))
print("  20行の大きさ", [round(body[k]["nd"] / int(gs[k]["canvas_px"]), 3) for _, k in rows])
