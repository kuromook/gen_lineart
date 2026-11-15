"""Q3 黒消し v3: 新しい対照107層と825層の集計(登録 doc/q3_kuro_keshi_coverage_registration_20261115.md + 追補1・2)。

規則・閾値は登録で固定。ここで変えない。C1 は新しい対照(K′・H′・P′)だけで読む。825層は標本内(IC3)。
C1 を満たしたときだけ20行の候補を引く(種 20261115)。選別は系ごとに印字する。
"""
import csv, hashlib, json, random
from collections import defaultdict, Counter
from pathlib import Path

Q1, Q2, Q3 = Path("data/q1"), Path("data/q2"), Path("data/q3")
BLACK, COV, BIG = 0.90, 0.90, 0.02
R_STRAIGHT, R_PAR, R_W = 0.95, 0.90, 15.0
BAR_WORDS = {"縦", "横", "横短", "縦短", "二本消し", "三本消し"}
KNOWN = {("F:\\manuscripts\\2020\\ichigo\\robo\\page0010.clip", "27"),
         ("F:\\manuscripts\\2021\\boxing\\ishikawa\\page0008.clip", "46"),
         ("F:\\manuscripts\\2024b\\fitness\\kurip\\page0035.clip", "131")}
ANSWERED = {("F:\\manuscripts\\2024\\kana\\faceman\\page0021.clip", "46")}

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
exp = {l.split()[1].lstrip("*"): l.split()[0] for l in open(Q3/"q3_fresh_controls_columns_20261116.sha256")}
for n, h in exp.items():
    assert sha(Q3/n) == h, n
    print(f"sha256 一致 {n} {h[:16]}")
print(f"sha256 一覧 q3_fresh_controls_20261115.csv {sha(Q3/'q3_fresh_controls_20261115.csv')[:16]}(固定値 d509f68a8d9b29c0)")

def load(lay_grey, lay_bar, comp_bar):
    g = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(lay_grey))}
    b = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(lay_bar))}
    c = defaultdict(list)
    for r in csv.DictReader(open(comp_bar)): c[(r["page_path"], r["layer_id"])].append(r)
    return g, b, c

def ru(c): return (int(c["n_holes"]) == 0 and float(c["straight_frac"]) >= R_STRAIGHT
                   and float(c["par_frac"]) >= R_PAR and float(c["w_par_med"]) >= R_W)
def judge(gr, cs):
    nd, canvas = int(gr["n_drawn"]), int(gr["canvas_px"])
    pb = int(gr["n_pure_black"]) / nd
    rus = [c for c in cs if ru(c)]
    big = [c for c in rus if int(c["area"]) > BIG * canvas]
    cov = sum(int(c["area"]) for c in rus) / nd
    return dict(pb=pb, cov=cov, nbig=len(big), nru=len(rus), ncomp=len(cs),
                A3c=pb >= BLACK and cov >= COV and not big, A3c_nosize=pb >= BLACK and cov >= COV,
                A3r=pb >= BLACK and len(rus) >= 1, A4=pb >= BLACK,
                maxfrac=max((int(c["area"]) / canvas for c in cs), default=0.0))

# ---- 新しい対照
lst3 = list(csv.DictReader(open(Q3/"q3_fresh_controls_20261115.csv")))
g3, b3, c3 = load(Q3/"q3_fresh_controls_greystats_layers_20261116.csv", Q3/"q3_fresh_controls_bar_layers_20261116.csv",
                  Q3/"q3_fresh_controls_bar_components_20261116.csv")
assert len(lst3) == 107 and all((r["page_path"], r["layer_id"]) in g3 for r in lst3)
print("\n## IC1: 器具の版 6433833(納品書の言明。作業木で同じ版を取り出した)")
ic2 = Counter()
sel, rows3 = Counter(), []
for r in lst3:
    k = (r["page_path"], r["layer_id"]); grp = r["group"][:2]; gr, br = g3[k], b3[k]
    sel[(grp, "引いた")] += 1
    assert gr["render_status"] == br["render_status"]
    if gr["render_status"] != "描いた": sel[(grp, gr["render_status"])] += 1; continue
    cs = c3[k]
    ic2["面積の和 ≤ n_drawn" if sum(int(c["area"]) for c in cs) <= int(gr["n_drawn"]) else "面積の和 > n_drawn"] += 1
    ic2["行数 = n_components_ge400" if len(cs) == int(br["n_components_ge400"]) else "行数 ≠"] += 1
    sel[(grp, "評価")] += 1
    rows3.append(dict(k=k, grp=grp, era=r["period"], unit=r["split_unit"], **judge(gr, cs)))
print("## IC2:", dict(ic2))
print("\n## 選別(新しい対照)")
for grp in ("K′", "H′", "P′"):
    print(f"  {grp}: " + " / ".join(f"{w} {v}" for (g_, w), v in sorted(sel.items()) if g_ == grp))

print("\n## C1(新しい対照): A3c が K′ 0、H′ ≤ 1、P′ 0")
res = {}
for grp in ("K′", "H′", "P′"):
    rs = [x for x in rows3 if x["grp"] == grp]
    res[grp] = sum(x["A3c"] for x in rs)
    print(f"  {grp}: A3c {res[grp]}/{len(rs)}  (時期別 " + " / ".join(f"{e} {sum(x['A3c'] for x in rs if x['era']==e)}/{sum(1 for x in rs if x['era']==e)}" for e in ("新", "旧"))
          + f")  報告: A3c−大きさ {sum(x['A3c_nosize'] for x in rs)} / A3r {sum(x['A3r'] for x in rs)} / A4 {sum(x['A4'] for x in rs)}")
c1 = res["K′"] == 0 and res["H′"] <= 1 and res["P′"] == 0
print("  C1:", "満たす" if c1 else "満たさない", f"(K′ の描画できなかった {sel[('K′','描画できなかった')]} 層は未試験。H′ は 7層で弱い —— 追補2)")
print("\n## H′ の層ごと(NC2・NC4)")
for x in rows3:
    if x["grp"] == "H′":
        print(f"  {x['era']} {x['k'][0].split(chr(92))[2]} 層{x['k'][1]}: 純黒 {x['pb']:.3f} cov {x['cov']:.3f} 成分 {x['ncomp']} 長方形の和 {x['nru']} 大きすぎる {x['nbig']} 最大の成分/頁 {x['maxfrac']:.4f} → A3c {int(x['A3c'])} / A3c−大きさ {int(x['A3c_nosize'])} / A3r {int(x['A3r'])}")

# ---- 825層(IC3、標本内)
lst = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(Q1/"grey_stats_bin1_layers_20261111.csv"))}
g1, b1, c1c = load(Q1/"grey_stats_bin1_layers_result_20261112.csv", Q2/"q2_bar_run825_layers_20261115.csv",
                   Q2/"q2_bar_run825_components_20261115.csv")
UNIT = {r["page_path"]: r["split_unit"] for r in csv.DictReader(open(Q1/"q1_split_unit_by_page.csv"))}
Q1ROWS = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(Q1/"hearing_q1_trial17_key_20261112.csv"))}
SHORT = {"黒消しの材料A(名前)": "S", "黒消しの材料B(モザイクの中の葉)": "M", "対照 用紙": "P", "対照 コマ枠(枠そのもの)": "K", "対照 髪や服のベタ": "H"}
rows = []
for k, l in lst.items():
    if g1[k]["render_status"] != "描いた": continue
    y = k[0].split("\\")[2]
    rows.append(dict(k=k, g=SHORT[l["group"]], y=y, era="新" if y[:4] >= "2020" else "旧", u=UNIT[k[0]], **judge(g1[k], c1c[k])))
print("\n## IC3(標本内。点検ではない): 825層")
print("系\t時期\t評価\tA3c\tA3c−大きさ\tA3r\tA4")
for g in ("S", "M", "P", "K", "H"):
    for e in ("旧", "新"):
        rs = [x for x in rows if x["g"] == g and x["era"] == e]
        if rs: print(f"{g}\t{e}\t{len(rs)}\t{sum(x['A3c'] for x in rs)}\t{sum(x['A3c_nosize'] for x in rs)}\t{sum(x['A3r'] for x in rs)}\t{sum(x['A4'] for x in rs)}")
for k in sorted(KNOWN):
    x = next(x for x in rows if x["k"] == k)
    print(f"  既知 {x['y']} 層{k[1]}: A3c {int(x['A3c'])} cov {x['cov']:.3f} 大きすぎる {x['nbig']}")
ans = {json.loads(l)["item_id"]: json.loads(l)["value"] for l in open(Q1/"hearing/answers.jsonl")}
e = Counter()
for r in csv.DictReader(open(Q1/"hearing_q1_trial17_key_20261112.csv")):
    x = next(x for x in rows if x["k"] == (r["page_path"], r["layer_id"]))
    yes = ans[f"q1t17_{int(r['pos']):02d}"] == "yes"
    for a in ("A3c", "A3c_nosize", "A3r", "A4"): e[a] += x[a] != yes
    e["A2"] += (x["g"] == "S") != yes; e["A2m"] += (x["g"] in "SM") != yes
print(f"  Q1 の17行の誤り(標本内): A2 {e['A2']} / A2m {e['A2m']} / A3c {e['A3c']} / A3c−大きさ {e['A3c_nosize']} / A3r {e['A3r']} / A4 {e['A4']}")
print("  S・M で A3c が落とした理由: " + str(Counter(
    ("純黒<0.90" if x["pb"] < BLACK else "大きすぎる" if x["nbig"] else "cov<0.90") for x in rows if x["g"] in "SM" and not x["A3c"])))

if not c1:
    print("\nC1 を満たさないので20行は引かない(登録)")
else:
    cells = {"両方陽性": lambda x: x["g"] == "S" and x["A3c"], "A2だけ": lambda x: x["g"] == "S" and not x["A3c"],
             "A3cだけ": lambda x: x["g"] == "M" and x["A3c"], "両方陰性": lambda x: x["g"] == "M" and not x["A3c"]}
    rng, out = random.Random(20261115), []
    print("\n## 20行の候補(A2 × A3c、種 20261115)")
    for nm, pred in cells.items():
        cand = [x for x in rows if x["g"] in "SM" and pred(x) and x["k"] not in Q1ROWS | KNOWN | set(ANSWERED)]
        rng.shuffle(cand)
        picked, used = [], set()
        for x in cand:
            if x["u"] not in used: picked.append(x); used.add(x["u"])
            if len(picked) == 5: break
        for x in cand:
            if len(picked) == 5: break
            if x not in picked: picked.append(x)
        print(f"  {nm}: 候補 {len(cand)} → {len(picked)}")
        for x in picked:
            print(f"    {x['g']} {x['era']} {x['y']} {x['u'].split(chr(92))[-1]} 層{x['k'][1]} cov {x['cov']:.3f} 大きすぎる {x['nbig']}")
            out.append((nm, x))
    with open(Q3/"q3_trial20_candidates.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["cell", "group", "era", "page_path", "layer_id", "split_unit", "A2", "A2m", "A3c", "A3r", "A4"])
        for nm, x in out: w.writerow([nm, x["g"], x["era"], x["k"][0], x["k"][1], x["u"], int(x["g"] == "S"), 1, int(x["A3c"]), int(x["A3r"]), int(x["A4"])])
    print(f"書いた: {Q3/'q3_trial20_candidates.csv'}({len(out)}行。作者に渡す前にユーザーの承認)")
