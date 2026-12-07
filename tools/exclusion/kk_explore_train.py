"""計画 plan_kuro_keshi_stats_from_named 追補1 の学習側だけで、統計量の分布を並べる(探り、点数ではない)。
P = 名前で確定(7つの名前の完全一致)/ U = K2 1 × 名前の外 × 線画系でない(答えの無い層)/ L = 作者が黒消しでないと答えた行(Q35・Q36、学習側だけ)。
評価側(U13・U7・marisa)の層は読み込んでも印字しない。印字 data/q35/kk_explore_train_print_20261208.txt"""
import csv, collections, statistics as st, json
exec(open("tools/exclusion/q35_draw.py").read().split("# 20行")[0].replace("print(", "(lambda *a, **k: None)("))
import duckdb
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
E = {"縦", "横", "横短", "縦短", "二本消し", "三本消し", "keshi"}
names = {}
for pp, lid, n in con.execute("select page_path, layer_id, name from layers where not folder").fetchall(): names[(pp, str(lid))] = n
su = {r["page_path"]: r["split_unit"] for r in csv.DictReader(open("/home/sh1/deepl/lineart-census/data/census_full/p_split_columns_20261107.csv"))}
wd = lambda pp: pp.split("\\")[3]
work_unit = {}
for pp, u in su.items():
    if u: work_unit.setdefault(wd(pp), u)
def unit(pp): return su.get(pp) or work_unit.get(wd(pp)) or ("W:" + wd(pp))
EVAL = {"U13", "U7", "W:marisa"}
side = lambda pp: "評価" if unit(pp) in EVAL else "学習"
frac = {k: body[k]["nd"] / int(gs[k]["canvas_px"]) for k in body}
K2 = lambda k: body[k]["KS"] and frac[k] < .02
lab = {}
for r in csv.DictReader(open("data/census/q35_author_labels_20261207.csv")): lab[(r["page_path"], r["layer_id"])] = r["author_label"]
ans = {}
for l in open("data/frames/q36_hearing/q36_kuro_keshi_small_20261208_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a["label"]
for r in json.load(open("data/frames/q36_hearing/arm_log.json")): lab[(r["page_path"], str(r["layer_id"]))] = ans[r["id"]]
def feats(k):
    g = gs[k]; nd = int(g["n_drawn"]); rc = [c for c in comps.get(k, []) if isrect(c)]
    ws = [float(c["w_par_med"]) for c in rc]; ls = [int(c["area"]) / max(float(c["w_par_med"]), 1) for c in rc]
    return dict(pb=body[k]["pb"], grey_mid=int(g["grey_mid"] or 0) / nd, colour=int(g["colour_opaque"] or 0) / nd, page_frac=frac[k],
                n_comp=int(bar[k]["n_components_ge400"] or 0), n_rect=len(rc), rshare=body[k]["rshare"],
                w_med=st.median(ws) if ws else None, l_med=st.median(ls) if ls else None,
                aspect=st.median([l / max(w, 1) for l, w in zip(ls, ws)]) if ws else None, w_spread=(max(ws) - min(ws)) if ws else None)
G = collections.defaultdict(list); cnt = collections.Counter()
for k in body:
    n = names.get(k, ""); s = side(k[0]); cnt[(s, "列在り")] += 1
    if n in E: grp = "P"
    elif k in lab: grp = "L黒消し" if lab[k] == "黒消し" else "L黒消しでない"
    elif K2(k) and body[k]["group"] == "その他": grp = "U"
    else: continue
    cnt[(s, grp)] += 1
    if s == "学習": G[grp].append(feats(k))
print("層の数(側 × 群)", dict(sorted(cnt.items())))
def q(v):
    v = sorted(x for x in v if x is not None)
    if not v: return "-"
    p = lambda a: v[min(len(v) - 1, int(a * len(v)))]
    return f"n{len(v)} p05 {p(.05):.4g} p25 {p(.25):.4g} 中 {p(.5):.4g} p75 {p(.75):.4g} p95 {p(.95):.4g}"
for f in ["pb", "grey_mid", "colour", "page_frac", "n_comp", "n_rect", "rshare", "w_med", "l_med", "aspect", "w_spread"]:
    print(f"\n## {f}")
    for g in ["P", "L黒消し", "L黒消しでない", "U"]: print(f"  {g:8s} {q([x[f] for x in G[g]])}")
print("\n## P の幅(w_med)の頻度 上位", collections.Counter(round(x["w_med"]) for x in G["P"] if x["w_med"]).most_common(12))
print("## U の幅(w_med)の頻度 上位", collections.Counter(round(x["w_med"]) for x in G["U"] if x["w_med"]).most_common(12))

# 学習側の分布を見た後の仮の規則(探り): 純黒 ≥ .999 ∧ 長方形の和 ≥ .8 ∧ 頁の 0.5% 未満 ∧ 幅 30〜130 ∧ 縦横比 ≥ 1.8
def R(f): return f["pb"] >= .999 and f["rshare"] >= .8 and f["page_frac"] < .005 and f["w_med"] is not None and 30 <= f["w_med"] <= 130 and f["aspect"] >= 1.8
print("\n## 仮の規則 R(学習側を見た後の線、探り)")
for g in ["P", "L黒消しでない", "U"]: print(f"  {g}: R 1 = {sum(R(x) for x in G[g])}/{len(G[g])}")
allnon = collections.Counter(); hits = []
for k in body:
    n = names.get(k, "")
    if n in E or side(k[0]) != "学習" or not body[k]["nrect"]: continue
    f = feats(k)
    if R(f): allnon[body[k]["group"]] += 1; hits.append((k, n))
print("  学習側の名前の外(全群、答えの有無を問わない)で R 1:", dict(allnon))
print("  その名前", collections.Counter(n for _, n in hits).most_common(15))
print("  作者の札の在る行", [(n, lab[k]) for k, n in hits if k in lab])
x30 = {(r["page_path"], r["layer_id"]): r["q"] for r in csv.DictReader(open("data/q35/q37_draw_x30_20261208.csv"))}
print("  R 1 の名前の外の層のうち Q37 の X 30行に在る", [(n, x30[k]) for k, n in hits if k in x30], "/ 作品", collections.Counter(wd(k[0]) for k, _ in hits))
why = collections.Counter()
for x in G["P"]:
    if R(x): continue
    why[tuple(c for c, ok in [("純黒<.999", x["pb"] >= .999), ("長方形<.8", x["rshare"] >= .8), ("頁≥0.5%", x["page_frac"] < .005),
                             ("幅外", x["w_med"] is not None and 30 <= x["w_med"] <= 130), ("縦横比<1.8", x["aspect"] is not None and x["aspect"] >= 1.8)] if not ok)] += 1
print("  P で R 0 の理由", dict(why))
