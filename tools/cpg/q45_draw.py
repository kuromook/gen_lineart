"""Q45(doc/q45_cpg_kuro_keshi_folder_ks_registration_20261212.md): 点検 IC-R・IC2・IC3、KS′・KR の数、30行の抽選。
定数は Q35 のまま(isrect: 穴 0・直線 ≥ .95・平行 ≥ .90・幅 ≥ 15 / KS′: 長方形の和の面積 / 描いた画素 ≥ .8 / KR: 長方形 ≥ 1)。
30行: KS′ 1 から 15 / KS′ 0 から 15(足りない側は全部、空きは他方へ)。各側 name ≤ 5、1作品 ≤ 8、種 20261216。
出力: data/cpg/q45_draw30_20261212.csv
"""
import csv, collections, filecmp, hashlib, os, random
POP = os.environ.get("POP", "v1")  # v2 = census の写しの組 v1 で遅い方を落とした 242層(追補3)

D = "data/census/q45_cpg_ks_20261212/q45_20261212/"
key = lambda r: (r["page_path"], str(r["layer_id"]))
rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))

order = {(r["cpg_path"], r["index"]): r for r in rd("outbox/q45_cpg_kuro_keshi_ks_order_20261212.csv")}
bar = {key(r): r for r in rd(D + "q45_bar_layers_20261212.csv")}
gs = {key(r): r for r in rd(D + "q45_greystats_layers_20261212.csv")}
comps = collections.defaultdict(list)
for c in rd(D + "q45_bar_components_20261212.csv"): comps[key(c)].append(c)
print("一覧", len(order), "/ 層の表", len(bar), len(gs), "/ 成分", sum(len(v) for v in comps.values()))
print("鍵が一覧と同じ:", set(bar) == set(order) == set(gs))

def isrect(c):
    return (int(c["n_holes"]) == 0 and float(c["straight_frac"] or 0) >= 0.95
            and float(c["par_frac"] or 0) >= 0.90 and float(c["w_par_med"] or 0) >= 15)

# ---- 点検 ----
print("\n## 点検")
same = filecmp.cmp(D + "q45_icr_synthetic_20261212.csv", "data/q35/q35_20261206/q35_icr_synthetic_20261206.csv", shallow=False)
print("IC-R: Q35 の IC-R(Q2 final_icr とバイト同一と申告され Q35 で受けたもの)とバイト同一:", same)

ic2b = {key(r): r for r in rd(D + "q45_ic2_bar_layers.csv")}
ic2g = {key(r): r for r in rd(D + "q45_ic2_grey_layers.csv")}
ic2c = collections.defaultdict(list)
for c in rd(D + "q45_ic2_bar_components.csv"): ic2c[key(c)].append(c)
exp = rd("data/q35/q35_ic2_expected_20261129.csv")
ok2 = 0
for r in exp:
    k = key(r); g = ic2g.get(k)
    if not g or g["render_status"] != "描いた": print("  IC2 描けていない", k); continue
    nd = int(g["n_drawn"]); ks = int(sum(int(c["area"]) for c in ic2c[k] if isrect(c)) / nd >= .8)
    ok2 += str(ks) == r["KS_expected"]
print(f"IC2: KS が Q33 の札の表(Q31 の列)と {ok2}/{len(exp)} 一致")

cs = {}
for r in csv.DictReader(open("../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv", encoding="utf-8")):
    k = (r["cpg_path"], r["index"])
    if k in order: cs[k] = r
d3 = [int(gs[k]["n_drawn"]) - int(cs[k]["n_px_canvas"]) for k in order]
print(f"IC3: n_drawn = cs_v3 n_px_canvas {sum(x == 0 for x in d3)}/{len(d3)}(差 0 が 99% 以上で合格)。n_px と同じ {sum(int(gs[k]['n_drawn']) == int(cs[k]['n_px']) for k in order)}")
IC_OK = same and ok2 == len(exp) and sum(x == 0 for x in d3) >= .99 * len(d3)
print("点検の合否:", "合格 → 読む" if IC_OK else "不合格 → 読まない")
if not IC_OK: raise SystemExit(1)

# ---- 列 ----
def year(pp): return pp.split("\\")[2]
def work(pp): return "\\".join(pp.split("\\")[:4])
feat, drop = {}, collections.Counter()
keep = {(r["cpg_path"], r["index"]) for r in csv.DictReader(open("data/cpg/q45_population_v2_keys_20261213.csv", encoding="utf-8"))} if POP == "v2" else set(order)
for k in order:
    if k not in keep: drop["バイト同一の写しの遅い方(census v1)"] += 1; continue
    b, g = bar[k], gs[k]
    if b["render_status"] != "描いた" or g["render_status"] != "描いた": drop["描いていない"] += 1; continue
    nd = int(g["n_drawn"]); rc = [c for c in comps[k] if isrect(c)]
    rs = sum(int(c["area"]) for c in rc) / nd
    feat[k] = dict(grp=order[k]["group"], nd=nd, nrect=len(rc), rshare=round(rs, 3), KS=int(rs >= .8), KR=int(len(rc) >= 1),
                   pb=round(int(g["n_pure_black"]) / nd, 3), share_page=round(nd / int(g["canvas_px"]), 4))
print("\n落とした(理由別)", dict(drop) or "0")

print("\n## KS′・KR の数(答えを見る前)")
for grp in ("folder", "name"):
    s = [k for k in feat if feat[k]["grp"] == grp]
    print(f"  {grp}: 層 {len(s)} / KS′ 1 {sum(feat[k]['KS'] for k in s)} / KR 1 {sum(feat[k]['KR'] for k in s)} / KS′0∧KR1 {sum(1 for k in s if feat[k]['KR'] and not feat[k]['KS'])}")
for side in (1, 0):
    s = [k for k in feat if feat[k]["KS"] == side]
    print(f"  KS′ {side}: 年 {sorted(collections.Counter(year(k[0]) for k in s).items())} / 作品 {len({work(k[0]) for k in s})}")
print("  純黒の割合: 1.0 の層", sum(f["pb"] == 1.0 for f in feat.values()), "/", len(feat))

# ---- 30行 ----
rnd = random.Random(20261216)
used_w = collections.Counter()
# SIG=1(追補3、ユーザー 12-13「組からは1行だけ引く」): (頁フォルダー名の末尾2つ・層番号・描いた画素)が同じ層は引くときだけ1つの候補。母集団は変えない
SIG = os.environ.get("SIG") == "1"
sigof = lambda k: (tuple(k[0].split("\\")[-3:-1]), k[1], feat[k]["nd"])
used_sig = set()
def pick(cands, n, base=()):
    cands = sorted(cands); rnd.shuffle(cands); out = []
    for k in cands:
        if len(out) >= n: break
        if k in base: continue
        if SIG and sigof(k) in used_sig: continue
        if used_w[work(k[0])] >= 8: continue
        if feat[k]["grp"] == "name" and sum(feat[x]["grp"] == "name" for x in list(base) + out) >= 5: continue
        out.append(k); used_w[work(k[0])] += 1; used_sig.add(sigof(k))
    return out
ks1 = [k for k in feat if feat[k]["KS"]]; ks0 = [k for k in feat if not feat[k]["KS"]]
n1 = min(15, len(ks1)); n0 = min(15 + (15 - n1), len(ks0)); n1 = min(30 - n0, len(ks1))
A = pick(ks1, n1); B = pick(ks0, n0)
if len(A) + len(B) < 30:  # 登録「空いた行は他方へ回して数を印字」(1作品 8行の上限で KS′ 0 が届かなかったとき)
    short = 30 - len(A) - len(B)
    if len(B) < n0: extra = pick(ks1, short, A); A += extra; print(f"KS′ 0 が {n0 - len(B)} 行届かず(1作品 8行の上限)→ KS′ 1 へ {len(extra)} 行回した")
print(f"\n## 30行: KS′ 1 {len(A)}(狙い {n1})/ KS′ 0 {len(B)}(狙い {n0})")
for nm, s in (("KS′ 1", A), ("KS′ 0", B)):
    print(f"  {nm}: folder {sum(feat[k]['grp']=='folder' for k in s)} name {sum(feat[k]['grp']=='name' for k in s)} / 作品 {len({work(k[0]) for k in s})} / 年 {sorted(collections.Counter(year(k[0]) for k in s).items())}")
print("  1作品の最多", max(used_w.values()), "/ 非表示", sum(cs[k]["visible"] not in ("1", "True", "true") for k in A + B))
fn = "data/cpg/q45_draw30_20261212.csv" if POP == "v1" else ("data/cpg/q45_draw30_v2b_20261213.csv" if SIG else "data/cpg/q45_draw30_v2_20261213.csv")
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["row", "side", "cpg_path", "index", "file", "group", "year", "work", "KS", "KR", "rshare", "n_rect", "n_drawn", "share_page", "visible"])
    for i, k in enumerate(A + B, 1):
        ft = feat[k]
        w.writerow([i, "KS1" if ft["KS"] else "KS0", k[0], k[1], order[k]["file"], ft["grp"], year(k[0]), k[0].split("\\")[3], ft["KS"], ft["KR"], ft["rshare"], ft["nrect"], ft["nd"], ft["share_page"], cs[k]["visible"]])
        print(f"  {i:2d} KS{ft['KS']} {ft['grp']:6s} {year(k[0])} rshare {ft['rshare']} 長方形 {ft['nrect']} 画素 {ft['nd']} 頁比 {ft['share_page']}")
print(fn, "sha256", hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])

# 写しの見込みが30行に残っていないか(報告。census の表ではバイトが違う組 —— 中身が同じ版の候補)
sig = collections.defaultdict(list)
for k in feat: sig[(tuple(k[0].split("\\")[-3:-1]), k[1], feat[k]["nd"])].append(k)
cand = {k for v in sig.values() if len(v) > 1 for k in v}
print("母集団で(頁フォルダー名の末尾2つ・層番号・画素)が同じ組に入る層", len(cand), "/ 30行のうち", sum(k in cand for k in A + B))
pairs = [v for v in sig.values() if len(v) > 1 and sum(k in A + B for k in v) > 1]
print("30行に同じ組から2行以上", len(pairs), [[(A + B).index(k) + 1 for k in v if k in A + B] for v in pairs])
