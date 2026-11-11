"""Q1 黒消し: 便1 の集計(登録 doc/q1_kuro_keshi_registration_20261111.md + 追補1)。

規則 R・閾値は登録で固定。ここで変えない。点数(C2)は作者の20行が来るまで読めないので、
この器具は IC1〜IC3 / C1 / NC4 / 腕の発火と、20行の候補の抽出(種 20261111)だけを出す。
選別は測定: 系ごとに 引いた / 空 / 描画失敗 / 打ち切り / 評価 を印字する。
"""
import csv, hashlib, random, sys
from collections import defaultdict, Counter
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "data/q1")
MIN_AREA, RECT, BLACK, ANG = 400, 0.95, 0.90, 2.0  # 登録 R(固定)
KNOWN = {("F:\\manuscripts\\2020\\ichigo\\robo\\page0010.clip", "27"): 46112,
         ("F:\\manuscripts\\2021\\boxing\\ishikawa\\page0008.clip", "46"): 76193,
         ("F:\\manuscripts\\2024b\\fitness\\kurip\\page0035.clip", "131"): 240433}
SHORT = {"黒消しの材料A(名前)": "S", "黒消しの材料B(モザイクの中の葉)": "M", "対照 用紙": "P",
         "対照 コマ枠(枠そのもの)": "K", "対照 髪や服のベタ": "H"}

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
for f in ["grey_stats_bin1_layers_20261111.csv", "grey_stats_bin1_layers_result_20261112.csv",
          "grey_stats_bin1_components_20261112.csv", "layer_role_table_20261110_v2.csv"]:
    print(f"sha256 {f} {sha(D/f)}")

lst = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(D/"grey_stats_bin1_layers_20261111.csv"))}
res = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(D/"grey_stats_bin1_layers_result_20261112.csv"))}
comps = defaultdict(list)
for r in csv.DictReader(open(D/"grey_stats_bin1_components_20261112.csv")):
    comps[(r["page_path"], r["layer_id"])].append(r)
role = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(D/"layer_role_table_20261110_v2.csv"))}
assert set(lst) == set(res), "一覧と結果の層が合わない"

# 単位は census split_units.units() を読み取りで呼んだ写像(追補2。道からは作らない)
UNIT = {r["page_path"]: r["split_unit"] for r in csv.DictReader(open(D/"q1_split_unit_by_page.csv"))}
print(f"sha256 q1_split_unit_by_page.csv {sha(D/'q1_split_unit_by_page.csv')}")
def unit(p): return UNIT[p]
chk = Counter(unit(k[0]).replace("F:\\manuscripts\\", "") == role[k]["split_unit"] for k in lst if k in role)
print(f"単位(census 関数)と役割表 split_unit の一致: {dict(chk)}")

def h1h2(k):
    return "H2" if k in role and "ベタ" in (role[k]["author_comment"] or "") else "H1"

def feats(k):
    r = res[k]; nd = int(r["n_drawn"])
    big = [c for c in comps[k] if int(c["area"]) >= MIN_AREA]
    rect = (sum(int(c["area"]) for c in big) / sum(float(c["minrect_area"]) for c in big)) if big else 0.0
    rot = sum(1 for c in big if min(float(c["minrect_angle_deg"]) % 90, 90 - float(c["minrect_angle_deg"]) % 90) > ANG)
    pb = int(r["n_pure_black"]) / nd if nd else 0.0
    rects = [c for c in big if int(c["area"]) / float(c["minrect_area"]) >= RECT]
    rrot = sum(1 for c in rects if min(float(c["minrect_angle_deg"]) % 90, 90 - float(c["minrect_angle_deg"]) % 90) > ANG)
    # 打ち切り: 50成分で切られ、かつ50位の面積が MIN_AREA 以上なら、規則の入力が欠けうる
    trunc = int(r["n_components_dropped"]) > 0
    trunc_bites = trunc and comps[k] and min(int(c["area"]) for c in comps[k]) >= MIN_AREA
    return dict(nbig=len(big), rect=rect, rot=rot, pb=pb, nrect=len(rects), rrot=rrot, trunc=trunc, trunc_bites=bool(trunc_bites))

def A3v0(f): return f["nbig"] >= 2 and f["rect"] >= RECT and f["pb"] >= BLACK and f["rot"] >= 1
def A3(f): return f["nrect"] >= 2 and f["pb"] >= BLACK and f["rrot"] >= 1  # v1(追補2)
def A4(f): return f["pb"] >= BLACK
def NC4(f): return f["nrect"] >= 2 and f["pb"] >= BLACK and f["rrot"] == 0  # v1 の角度反転

rows = []
sel = Counter()
for k, l in lst.items():
    g = SHORT[l["group"]]; r = res[k]
    if g == "H": g = h1h2(k)
    sel[(g, "引いた")] += 1
    if r["render_status"] == "1画素も描かれていない": sel[(g, "空")] += 1; continue
    if r["render_status"] != "描いた": sel[(g, "描画失敗")] += 1; continue
    f = feats(k)
    if f["trunc"]: sel[(g, "打ち切り(50成分)")] += 1
    if f["trunc_bites"]: sel[(g, "打ち切りが規則の入力に掛かる")] += 1
    if k in role and role[k]["has_own_mask"] == "1": sel[(g, "自分のマスクあり")] += 1
    sel[(g, "評価")] += 1
    rows.append(dict(k=k, g=g, u=unit(k[0]), y=k[0].split("\\")[2], A2=g == "S", A2m=g in ("S", "M"),
                     A3=A3(f), A3v0=A3v0(f), A4=A4(f), NC4=NC4(f), **f))

G = ["S", "M", "P", "K", "H1", "H2"]
print("\n## 選別(系ごと)")
cols = ["引いた", "空", "描画失敗", "打ち切り(50成分)", "打ち切りが規則の入力に掛かる", "自分のマスクあり", "評価"]
print("系\t" + "\t".join(cols))
for g in G: print(g + "\t" + "\t".join(str(sel[(g, c)]) for c in cols))

print("\n## IC1 既知3層の n_drawn")
for k, v in KNOWN.items():
    print(f"  {k[0].split(chr(92))[2]} 層{k[1]}: 便1 {res[k]['n_drawn']} / 役割表 {v} -> {'一致' if int(res[k]['n_drawn']) == v else '不一致'}")
print("## IC2 既知3層で発火するか —— v0 は独立の点検、v1 は標本内(追補2。確認ではない)")
for k in KNOWN:
    f = feats(k); print(f"  {k[0].split(chr(92))[2]} 層{k[1]}: v0={A3v0(f)} v1(標本内)={A3(f)} 成分(≥400)={f['nbig']} 加重長方形性={f['rect']:.3f} 長方形成分={f['nrect']} うち回転={f['rrot']} 純黒={f['pb']:.3f}")
print("## IC3 用紙 P の成分数(1 が期待)")
print("  ", Counter(int(res[x['k']]['n_components_total']) for x in rows if x['g'] == 'P'))

print("\n## 腕の発火(系ごと。プールしない)")
print("系\t評価\tA3v0\tA3(v1)\tA4\tNC4(v1 角度反転)")
for g in G:
    rs = [x for x in rows if x["g"] == g]
    print(f"{g}\t{len(rs)}\t{sum(x['A3v0'] for x in rs)}\t{sum(x['A3'] for x in rs)}\t{sum(x['A4'] for x in rs)}\t{sum(x['NC4'] for x in rs)}")

print("\n## C1(対照)v1: A3 が K で 0、H で ≤1(H1+H2)、P で 0。v0 は 満たす(K 0/44・H 0/23・P 0/50、追補2)")
k3 = sum(x["A3"] for x in rows if x["g"] == "K"); h3 = sum(x["A3"] for x in rows if x["g"] in ("H1", "H2"))
p3 = sum(x["A3"] for x in rows if x["g"] == "P")
print(f"  K {k3}/{sel[('K','評価')]}(描画失敗 {sel[('K','描画失敗')]} は未試験) / H {h3}/{sel[('H1','評価')]+sel[('H2','評価')]} / P {p3}/{sel[('P','評価')]}")
print("  C1:", "満たす" if (k3 == 0 and h3 <= 1 and p3 == 0) else "満たさない")

print("\n## S・M の作品単位ごと(census split_unit)")
for g in ("S", "M"):
    by = defaultdict(list)
    for x in rows:
        if x["g"] == g: by[x["u"]].append(x)
    print(f"[{g}] 単位 {len(by)}")
    for u in sorted(by): print(f"  {u}\tv0 {sum(x['A3v0'] for x in by[u])} / v1 {sum(x['A3'] for x in by[u])} / 評価 {len(by[u])}")

# 20行の候補(登録: 2x2 の各セル5行、単位が重ならないよう優先、種 20261111、既知3層は入れない)
cells = {"両方陽性": lambda x: x["A2"] and x["A3"], "A2だけ": lambda x: x["A2"] and not x["A3"],
         "A3だけ": lambda x: (not x["A2"]) and x["A3"], "両方陰性": lambda x: (not x["A2"]) and not x["A3"]}
rng = random.Random(20261111)
out = []
print("\n## 20行の候補(セルごと 候補数 → 取った数)")
for name, pred in cells.items():
    cand = [x for x in rows if x["g"] in ("S", "M") and pred(x) and x["k"] not in KNOWN]
    rng.shuffle(cand)
    picked, used = [], set()
    for x in cand:  # 単位が重ならないものを先に
        if x["u"] not in used: picked.append(x); used.add(x["u"])
        if len(picked) == 5: break
    for x in cand:
        if len(picked) == 5: break
        if x not in picked: picked.append(x)
    print(f"  {name}: 候補 {len(cand)} → {len(picked)}")
    for x in picked: out.append((name, x))
with open(D/"q1_trial20_candidates.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["cell", "group", "page_path", "layer_id", "split_unit", "A2", "A3", "A4"])
    for name, x in out: w.writerow([name, x["g"], x["k"][0], x["k"][1], x["u"], int(x["A2"]), int(x["A3"]), int(x["A4"])])
print(f"書いた: {D/'q1_trial20_candidates.csv'}({len(out)}行。作者に渡す前にユーザーの承認)")
