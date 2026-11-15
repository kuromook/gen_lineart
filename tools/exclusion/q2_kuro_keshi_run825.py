"""Q2 黒消し v2: 825層の列の集計(登録 doc/q2_kuro_keshi_v2_registration_20261112.md + 追補1〜8)。

規則・閾値は登録で固定。ここで変えない。主の値(C2)は作者の新しい20行が来るまで読めないので、
この器具は IC2(標本内)/ IC3 / C1 / NC / 腕の発火(時期ごと)/ 盲点の印字 / 20行の候補(種 20261113)を出す。
選別は測定: 系ごとに 引いた / 空 / 描画失敗 / 成分なし / 評価 を印字する。
"""
import csv, hashlib, random, subprocess, sys, json
from collections import defaultdict, Counter
from pathlib import Path

Q1, Q2 = Path("data/q1"), Path("data/q2")
BLACK = 0.90
# A3r(追補7、固定)
R_STRAIGHT, R_PAR, R_W = 0.95, 0.90, 15.0
# A3v2(登録 §Arms + 追補1、固定)
V_RATIO, V_IOU, V_SEGMAX, V_W = 1.5, 0.90, 8, 15.0
# A5(追補2、固定)
A5_GRID, A5_TOL, A5_RECT = [31 + 10 * i for i in range(10)], 1.5, 0.90
BAR_WORDS = {"縦", "横", "横短", "縦短", "二本消し", "三本消し"}  # A2v(追補2)
KNOWN = {("F:\\manuscripts\\2020\\ichigo\\robo\\page0010.clip", "27"),
         ("F:\\manuscripts\\2021\\boxing\\ishikawa\\page0008.clip", "46"),
         ("F:\\manuscripts\\2024b\\fitness\\kurip\\page0035.clip", "131")}
ANSWERED = {("F:\\manuscripts\\2024\\kana\\faceman\\page0021.clip", "46"): "A-5 「黒けし」"}  # 追補4
SHORT = {"黒消しの材料A(名前)": "S", "黒消しの材料B(モザイクの中の葉)": "M", "対照 用紙": "P",
         "対照 コマ枠(枠そのもの)": "K", "対照 髪や服のベタ": "H"}

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
for f in [Q1/"grey_stats_bin1_layers_20261111.csv", Q1/"grey_stats_bin1_layers_result_20261112.csv",
          Q1/"grey_stats_bin1_components_20261112.csv", Q1/"hearing_q1_trial17_key_20261112.csv",
          Q2/"q2_bar_run825_layers_20261115.csv", Q2/"q2_bar_run825_components_20261115.csv"]:
    print(f"sha256 {f.name} {sha(f)[:16]}")
exp = {l.split()[1].lstrip("*"): l.split()[0] for l in open(Q2/"deliver_census_q2_bar_columns_825_20261115.sha256")}
for n in ("q2_bar_run825_layers_20261115.csv", "q2_bar_run825_components_20261115.csv"):
    print(f"  .sha256 照合 {n}: {'一致' if exp[n] == sha(Q2/n) else '不一致'}")
    assert exp[n] == sha(Q2/n)

lst = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(Q1/"grey_stats_bin1_layers_20261111.csv"))}
res1 = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(Q1/"grey_stats_bin1_layers_result_20261112.csv"))}
lay2 = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(Q2/"q2_bar_run825_layers_20261115.csv"))}
c1 = {}
for r in csv.DictReader(open(Q1/"grey_stats_bin1_components_20261112.csv")):
    c1[(r["page_path"], r["layer_id"], r["rank"])] = r
comps = defaultdict(list)
for r in csv.DictReader(open(Q2/"q2_bar_run825_components_20261115.csv")):
    comps[(r["page_path"], r["layer_id"])].append(r)
UNIT = {r["page_path"]: r["split_unit"] for r in csv.DictReader(open(Q1/"q1_split_unit_by_page.csv"))}
Q1ROWS = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(Q1/"hearing_q1_trial17_key_20261112.csv"))}
assert set(lst) == set(res1) == set(lay2), "一覧と結果の層が合わない"
assert len(Q1ROWS) == 17

# 葉の名前(A2v)は census の構造 DB を読み取りで引く(列は作らない)
q = ("import duckdb,json,sys;c=duckdb.connect('/home/sh1/deepl/census_db/manuscripts.duckdb',read_only=True);"
     "ks=json.load(sys.stdin);print(json.dumps({p+'|'+str(i):n for p,i,n in c.execute("
     "'select page_path,layer_id,name from layers where (page_path,layer_id) in (select unnest(?),unnest(?))',"
     "[[k[0] for k in ks],[int(k[1]) for k in ks]]).fetchall()}))")
NAME = json.loads(subprocess.run(["../lineart-census/venv/bin/python", "-c", q], input=json.dumps(list(lst)),
                                 capture_output=True, text=True, check=True).stdout)
def name(k): return NAME.get(k[0] + "|" + k[1])

# ---- IC3: 便1 と新しい便のつき合わせ
ic3 = Counter()
for k in lst:
    a, b = res1[k], lay2[k]
    ic3["render_status 一致" if a["render_status"] == b["render_status"] else "render_status 不一致"] += 1
    if b["render_status"] != "描いた": continue
    s = sum(int(c["area"]) for c in comps[k])
    ic3["面積≥400 の和 ≤ n_drawn" if s <= int(a["n_drawn"]) else "面積≥400 の和 > n_drawn(破れ)"] += 1
    ic3["n_components_total 一致" if a["n_components_total"] == b["n_components_total"] else "n_components_total 不一致"] += 1
    if len(comps[k]) != int(b["n_components_ge400"]): ic3["成分の行数 ≠ n_components_ge400"] += 1
    for c in comps[k]:
        o = c1.get((k[0], k[1], c["rank"]))
        if o is None: ic3["成分: 便1 に同じ順位なし(上位50の外)"] += 1
        elif o["area"] == c["area"]: ic3["成分: 便1 と面積一致"] += 1
        else: ic3["成分: 便1 と面積不一致"] += 1
print("\n## IC3(便1 とのつき合わせ)")
for x, v in sorted(ic3.items()): print(f"  {x}: {v}")

def fl(c, x): return float(c[x]) if c[x] != "" else None
def rect_union(c, holes=True, width=True):
    return ((not holes or int(c["n_holes"]) == 0) and fl(c, "straight_frac") >= R_STRAIGHT
            and fl(c, "par_frac") >= R_PAR and (not width or fl(c, "w_par_med") >= R_W))
def bar_v2(c, width=True):
    al = c["w_from_all"] == "1"
    p10, p90, wm = (fl(c, "w_p10_all"), fl(c, "w_p90_all"), fl(c, "w_med_all")) if al else (fl(c, "w_p10"), fl(c, "w_p90"), fl(c, "w_med"))
    if p10 is None or p90 is None or wm is None or p10 <= 0: return False
    ns = int(c["n_segments"])
    return (int(c["n_holes"]) == 0 and p90 / p10 <= V_RATIO and fl(c, "recon_iou_ext") >= V_IOU
            and 1 <= ns <= V_SEGMAX and (not width or wm >= V_W))
def a5_comp(k, c):
    o = c1.get((k[0], k[1], c["rank"]))
    if o is None or o["area"] != c["area"]: return False
    short = min(float(o["minrect_w"]), float(o["minrect_h"]))
    return any(abs(short - g) <= A5_TOL for g in A5_GRID) and int(o["area"]) / float(o["minrect_area"]) >= A5_RECT

rows, sel = [], Counter()
for k, l in lst.items():
    g = SHORT[l["group"]]; b = lay2[k]; r = res1[k]
    sel[(g, "引いた")] += 1
    if b["render_status"] == "1画素も描かれていない": sel[(g, "空")] += 1; continue
    if b["render_status"] != "描いた": sel[(g, "描画失敗")] += 1; continue
    cs = comps[k]
    if not cs: sel[(g, "面積≥400 の成分なし")] += 1
    sel[(g, "評価")] += 1
    y = k[0].split("\\")[2]; era = "新" if y[:4] >= "2020" else "旧"
    pb = int(r["n_pure_black"]) / int(r["n_drawn"])
    ru = [c for c in cs if rect_union(c)]
    x = dict(k=k, g=g, u=UNIT[k[0]], y=y, era=era, pb=pb, name=name(k), ncomp=len(cs),
             A2=g == "S", A2m=g in ("S", "M"), A4=pb >= BLACK,
             A3r=pb >= BLACK and len(ru) >= 1, nru=len(ru),
             A3r_noholes=pb >= BLACK and any(rect_union(c, holes=False) for c in cs),
             A3r_nowidth=pb >= BLACK and any(rect_union(c, width=False) for c in cs),
             A3v2=pb >= BLACK and any(bar_v2(c) for c in cs),
             A3v2_nowidth=pb >= BLACK and any(bar_v2(c, width=False) for c in cs),
             A5=(era == "新") and pb >= BLACK and any(a5_comp(k, c) for c in cs),
             A2v=(era == "旧") and g == "M" and name(k) in BAR_WORDS,
             effect=(g == "M" and name(k) == "effect"),
             nfa=sum(c["w_from_all"] == "1" for c in cs),
             nfa_rect=sum(c["w_from_all"] == "1" and (lambda o: o is not None and o["area"] == c["area"]
                          and int(o["area"]) / float(o["minrect_area"]) >= 0.95)(c1.get((k[0], k[1], c["rank"]))) for c in cs),
             nfa_ru=sum(c["w_from_all"] == "1" and rect_union(c) for c in cs))
    rows.append(x)

G = ["S", "M", "P", "K", "H"]
print("\n## 選別(系ごと)")
cols = ["引いた", "空", "描画失敗", "面積≥400 の成分なし", "評価"]
print("系\t" + "\t".join(cols))
for g in G: print(g + "\t" + "\t".join(str(sel[(g, c)]) for c in cols))
print("  (「成分なし」は評価に含む。成分が無いので A3r・A3v2・A5 は発火しない)")

print("\n## IC2(標本内。点検ではない): 既知3層と Q1 の17行")
for k in sorted(KNOWN):
    x = next(x for x in rows if x["k"] == k)
    print(f"  既知 {x['y']} 層{k[1]}: A3r={int(x['A3r'])}(長方形の和の成分 {x['nru']}/{x['ncomp']}) A3v2={int(x['A3v2'])} A5={int(x['A5'])} 純黒={x['pb']:.3f}")
ans17 = {}
for a in map(json.loads, open(Q1/"hearing/answers.jsonl")):
    ans17[a["item_id"]] = a["value"]
key17 = list(csv.DictReader(open(Q1/"hearing_q1_trial17_key_20261112.csv")))
e = Counter()
for r in key17:
    k = (r["page_path"], r["layer_id"]); x = next(x for x in rows if x["k"] == k)
    yes = ans17[f"q1t17_{int(r['pos']):02d}"] == "yes"
    for arm in ("A2", "A2m", "A3r", "A3v2", "A4", "A5"): e[arm] += (x[arm] != yes)
    e["n"] += 1; e["yes"] += yes
print(f"  17行(はい {e['yes']}/{e['n']}): 誤り A2 {e['A2']} / A2m {e['A2m']} / A3r {e['A3r']} / A3v2 {e['A3v2']} / A4 {e['A4']} / A5 {e['A5']}  ← 標本内(規則を書く材料に使った)")

print("\n## 腕の発火(系 × 時期。プールしない)")
arms = ["A2", "A2m", "A2v", "effect", "A3r", "A3v2", "A5", "A4"]
print("系\t時期\t評価\t" + "\t".join(arms))
for g in G:
    for era in ("旧", "新"):
        rs = [x for x in rows if x["g"] == g and x["era"] == era]
        if rs: print(f"{g}\t{era}\t{len(rs)}\t" + "\t".join(str(sum(x[a] for x in rs)) for a in arms))
print("  A2v・effect は旧の M だけ / A5 は新だけ。A3v2 は報告の腕(器具の確認は標本内。追補8)")

print("\n## C1(対照。合計で読む): A3r が K で 0、H で ≤1、P で 0")
cnt = {g: (sum(x["A3r"] for x in rows if x["g"] == g), sel[(g, "評価")]) for g in "KHP"}
for g in "KHP": print(f"  {g}: {cnt[g][0]}/{cnt[g][1]}" + (f"(描画失敗 {sel[(g,'描画失敗')]} は未試験)" if sel[(g, '描画失敗')] else "")
       + f"  時期別 " + " / ".join(f"{era} {sum(x['A3r'] for x in rows if x['g']==g and x['era']==era)}/{sum(1 for x in rows if x['g']==g and x['era']==era)}" for era in ("旧", "新")))
ok = cnt["K"][0] == 0 and cnt["H"][0] <= 1 and cnt["P"][0] == 0
print("  C1:", "満たす" if ok else "満たさない")
print("  参考(報告の腕 A3v2): " + " / ".join(f"{g} {sum(x['A3v2'] for x in rows if x['g']==g)}/{cnt[g][1]}" for g in "KHP"))

print("\n## NC(報告)")
print("  NC1 穴の条件を外した A3r: K " + f"{sum(x['A3r_noholes'] for x in rows if x['g']=='K')}/{cnt['K'][1]}(予想: 多く拾う)")
print("  NC1 穴の条件を外した A3v2: K " + f"{sum(x['A3v2'] for x in rows if x['g']=='K')}→(参考)")
for g in ("S", "M"):
    for era in ("旧", "新"):
        rs = [x for x in rows if x["g"] == g and x["era"] == era]
        if rs: print(f"  NC4 太さを外す {g} {era}: A3r {sum(x['A3r'] for x in rs)}→{sum(x['A3r_nowidth'] for x in rs)} / A3v2 {sum(x['A3v2'] for x in rs)}→{sum(x['A3v2_nowidth'] for x in rs)}")

print("\n## 盲点の印字(追補1): 内部 0 の成分(w_from_all=1)")
for g in ("S", "M"):
    for era in ("旧", "新"):
        rs = [x for x in rows if x["g"] == g and x["era"] == era]
        if rs: print(f"  {g} {era}: 成分 {sum(x['nfa'] for x in rs)}(層 {sum(x['nfa']>0 for x in rs)})/ うち便1 長方形性 ≥0.95 {sum(x['nfa_rect'] for x in rs)} / うち A3r の長方形の和 {sum(x['nfa_ru'] for x in rs)}")

print("\n## S・M の作品単位ごと(時期の内側)")
for g in ("S", "M"):
    by = defaultdict(list)
    for x in rows:
        if x["g"] == g: by[(x["era"], x["u"])].append(x)
    print(f"[{g}] 単位 {len(by)}")
    for (era, u) in sorted(by):
        rs = by[(era, u)]
        print(f"  {era} {u.replace('F:'+chr(92)+'manuscripts'+chr(92),'')}\t評価 {len(rs)} / A3r {sum(x['A3r'] for x in rs)} / A3v2 {sum(x['A3v2'] for x in rs)} / A5 {sum(x['A5'] for x in rs)} / A4 {sum(x['A4'] for x in rs)}")

print("\n## 20行の外の別の印字(追補4、n=1。主の値に入れない)")
for k, why in ANSWERED.items():
    x = next((x for x in rows if x["k"] == k), None)
    print(f"  {k[0].split(chr(92))[2]} 層{k[1]} {why}: " + ("一覧に無い" if x is None else f"A2={int(x['A2'])} A3r={int(x['A3r'])} A3v2={int(x['A3v2'])} A5={int(x['A5'])} A4={int(x['A4'])}"))

# 20行(登録 §作者の判定 + 追補7: A2 × A3r の各セル5行、単位が重ならないよう優先、種 20261113)
cells = {"両方陽性": lambda x: x["A2"] and x["A3r"], "A2だけ": lambda x: x["A2"] and not x["A3r"],
         "A3rだけ": lambda x: (not x["A2"]) and x["A3r"], "両方陰性": lambda x: (not x["A2"]) and not x["A3r"]}
excl = Counter()
rng = random.Random(20261113)
out = []
print("\n## 20行の候補(セルごと 候補数 → 取った数)")
for nm, pred in cells.items():
    cand = []
    for x in rows:
        if x["g"] not in ("S", "M") or not pred(x): continue
        if x["k"] in Q1ROWS: excl[(nm, "Q1 の17行")] += 1; continue
        if x["k"] in KNOWN: excl[(nm, "既知3層")] += 1; continue
        if x["k"] in ANSWERED: excl[(nm, "他の聞き取りで答えあり")] += 1; continue
        cand.append(x)
    rng.shuffle(cand)
    picked, used = [], set()
    for x in cand:
        if x["u"] not in used: picked.append(x); used.add(x["u"])
        if len(picked) == 5: break
    for x in cand:
        if len(picked) == 5: break
        if x not in picked: picked.append(x)
    print(f"  {nm}: 候補 {len(cand)} → {len(picked)}  除外 " + ", ".join(f"{w} {excl[(nm, w)]}" for w in ("Q1 の17行", "既知3層", "他の聞き取りで答えあり")))
    for x in picked:
        print(f"    {x['g']} {x['era']} {x['y']} 単位 {x['u'].split(chr(92))[-1]} 層{x['k'][1]} A5={int(x['A5'])} A3v2={int(x['A3v2'])}")
        out.append((nm, x))
with open(Q2/"q2_trial20_candidates.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["cell", "group", "era", "page_path", "layer_id", "split_unit", "A2", "A2m", "A2v", "A3r", "A3v2", "A5", "A4"])
    for nm, x in out: w.writerow([nm, x["g"], x["era"], x["k"][0], x["k"][1], x["u"], *(int(x[a]) for a in ("A2", "A2m", "A2v", "A3r", "A3v2", "A5", "A4"))])
print(f"書いた: {Q2/'q2_trial20_candidates.csv'}({len(out)}行。作者に渡す前にユーザーの承認)")
