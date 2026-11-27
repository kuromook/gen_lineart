"""Q31 の前の探り: 名前 effect の層(2,294)で、効果線の推測 AF3 0 と 1 の分布を答え無しで印字する。
黒消しらしさ = 純黒の割合・長方形の和の成分(A3r の4条件、Q2 登録)・その面積の割合・本数(面積 >= 400 の成分の n_segments の和)。
写しの組の遅い方の頁を畳んだ数と畳まない数を両方。落とした層は理由別(規律9)。作者の答えは読まない(打ち切り16層の裁定は AF3 の値だけ見る)。"""
import csv, collections
D = "data/q31/"
order = list(csv.DictReader(open("outbox/q31_effect_layers_a3r_order_20261125.csv")))
key = lambda r: (r["page_path"], r["layer_id"])
af3 = {key(r): r["effect_line_guess_af3"] for r in order}
pop = {key(r): r for r in csv.DictReader(open("data/census/q30_kakimoji_population_20261125.csv"))}
bar = {key(r): r for r in csv.DictReader(open(D + "q31_effect_bar_layers_20261127.csv"))}
gs = {key(r): r for r in csv.DictReader(open(D + "q31_effect_greystats_layers_20261127.csv"))}
comps = collections.defaultdict(list)
for c in csv.DictReader(open(D + "q31_effect_bar_components_20261127.csv")): comps[key(c)].append(c)

def isrect(c):  # A3r の長方形の和の成分(Q2 登録 11-13)
    return (int(c["n_holes"]) == 0 and float(c["straight_frac"] or 0) >= 0.95
            and float(c["par_frac"] or 0) >= 0.90 and float(c["w_par_med"] or 0) >= 15)

drop = collections.Counter(); L = []
for k in af3:
    b, g = bar.get(k), gs.get(k)
    if b is None or g is None: drop["表に無い"] += 1; continue
    if g["render_status"] != "描いた" or int(g["n_drawn"] or 0) == 0: drop["greystats 描いていない:" + g["render_status"]] += 1; continue
    if b["render_status"] != "描いた": drop["黒消しの列 " + b["render_status"]] += 1; continue
    nd = int(g["n_drawn"]); pb = int(g["n_pure_black"]) / nd
    cs = comps.get(k, []); rc = [c for c in cs if isrect(c)]
    p = pop.get(k, {})
    L.append(dict(k=k, af3=af3[k], pb=pb, nrect=len(rc), rshare=sum(int(c["area"]) for c in rc) / nd,
                  nseg=sum(int(c["n_segments"] or 0) for c in cs if int(c["area"]) >= 400),
                  late=(p.get("earliest_in_copy_group") == "0")))
print("層", len(af3), "読めた", len(L)); [print("  落とした", k, v) for k, v in sorted(drop.items())]

def hist(vals, edges):
    out = []
    for lo, hi in zip(edges, edges[1:]): out.append(sum(lo <= v < hi for v in vals))
    return out
def show(title, f, edges, labels):
    print(f"\n## {title}")
    print("| 群 | n | " + " | ".join(labels) + " |"); print("|---|---:|" + "---:|" * len(labels))
    for fold in (False, True):
        for a in ("0", "1"):
            s = [x for x in L if x["af3"] == a and not (fold and x["late"])]
            print(f"| AF3 {a}{' 畳む' if fold else ''} | {len(s)} | " + " | ".join(map(str, hist([f(x) for x in s], edges))) + " |")

show("純黒の割合", lambda x: x["pb"], [0, .5, .8, .9, .95, .99, 1.01], ["<.5", ".5-.8", ".8-.9", ".9-.95", ".95-.99", "≥.99"])
show("長方形の和の成分の数", lambda x: x["nrect"], [0, 1, 2, 4, 10, 1e9], ["0", "1", "2-3", "4-9", "≥10"])
show("長方形の和の成分の面積 / 描いた画素", lambda x: x["rshare"], [0, 1e-9, .1, .3, .5, .8, 1.01], ["0", "<.1", ".1-.3", ".3-.5", ".5-.8", "≥.8"])
show("本数(面積 ≥ 400 の成分の n_segments の和)", lambda x: x["nseg"], [0, 1, 5, 10, 20, 30, 65, 100, 1e9], ["0", "1-4", "5-9", "10-19", "20-29", "30-64", "65-99", "≥100"])
print("\n## A3r(純黒 ≥ 0.90 かつ 長方形の和の成分 ≥ 1)の数")
for fold in (False, True):
    for a in ("0", "1"):
        s = [x for x in L if x["af3"] == a and not (fold and x["late"])]
        h = [x for x in s if x["pb"] >= .9 and x["nrect"] >= 1]
        h30 = [x for x in h if x["nseg"] < 30]
        print(f"AF3 {a}{' 畳む' if fold else ''}: {len(h)}/{len(s)}  (うち本数 < 30: {len(h30)})")
print("\n## 打ち切り16層の AF3(作者の裁定の層。裁定の中身はここで使わない)")
for r in csv.DictReader(open(D + "q31_author_rulings_20261127.csv")):
    for lid in r["layer_ids"].split(";"):
        k = (r["page_path"], lid); print(" ", r["page_path"].split("\\")[-3:], lid, "AF3", af3.get(k, "一覧に無い"), "黒消しの列", bar.get(k, {}).get("render_status"))
