"""Q48 30行(登録 doc/q48_cpg_effect_like_layers_by_stats_registration_20261215.md):
H: orient_coherence の上位から15行(n_coherent_px >= 1,000 の層だけ)/ L: 残りの層から一様に15行(種 20261223)。
どちらも表示の層だけ(自身と祖先)、層ごとに1作品 <= 2、同じ頁は1行(30行全体)、同じ頁の組は1候補(Q47 と同じ印: 親2段のフォルダー名+index+n_px_canvas)。
L の「残り」= 母集団の表示の層から H の15行を除いたもの(n_coherent_px の床は H だけ。L は量で寄せない帰無値の役)。
IC2(n_ink = n_px_canvas が99%以上)を先に印字。
追補1(12-16 12:24、ユーザー「追補で塗りと枠を外す」): H の候補から fill >= 0.5 と n_comp_ge400 < 10 を外す。値の組が同じ層は1候補。前(登録どおり)の H も印字する。出力 data/cpg/q48_draw30_20261216.csv / 画の一覧 outbox/q48_draw30_images_order_20261216.csv"""
import csv, collections, hashlib, random
K = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(open("data/cpg/q48_population_keys_20261215.csv", encoding="utf-8"))}
S = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(open("data/census/q48_cpg_layer_stats_20261215/q48_cpg_layer_stats_20261215.csv", encoding="utf-8"))}
assert set(K) == set(S), "鍵が合わない"
same = sum(S[k]["n_ink"] == K[k]["n_px_canvas"] for k in K); print(f"IC2: n_ink = n_px_canvas {same}/{len(K)} ({same/len(K):.4f}) -> {'通る' if same/len(K) >= .99 else '外れ'}")
st = collections.Counter(S[k]["status"] for k in K); print("status", dict(st))
CS = "../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"
need = set(K); WH = {}
for r in csv.DictReader(open(CS, encoding="utf-8")):
    k = (r["cpg_path"], r["index"])
    if k in need: WH[k] = r["n_white"]
P = [dict(**K[k], **{c: S[k][c] for c in ("orient_coherence", "n_coherent_px", "straight_frac_w", "n_comp_ge400", "converge_score", "n_pure_black", "ink_bbox_frac")}, n_white=WH.get(k, ""), fill=f"{int(S[k]['n_ink']) / (int(S[k]['canvas_w']) * int(S[k]['canvas_h'])) / max(float(S[k]['ink_bbox_frac']), 1e-9):.4f}") for k in K]
f = lambda v: float(v) if v not in ("", None) else float("nan")
W = lambda x: x["year"] + "/" + x["work"]
sig = lambda x: (tuple(x["cpg_path"].split("\\")[-3:-1]), x["index"], x["n_px_canvas"])
vis = [x for x in P if x["hidden_self_or_ancestor"] == "0"]
print(f"母集団 {len(P)} / 表示 {len(vis)} / 非表示(引かない) {len(P)-len(vis)}")
ge = [x for x in P if f(x["orient_coherence"]) >= .95]
print(f"orient_coherence >= .95(Q44 の線、借りた定数): {len(ge)} 層 / 名前の群 {dict(collections.Counter(x['name_group'] for x in ge))} / 年 {sorted(collections.Counter(x['year'] for x in ge).items())}")
hc = [x for x in vis if int(x["n_coherent_px"] or 0) >= 1000]
print(f"H の候補(表示 かつ n_coherent_px >= 1,000): {len(hc)}")
used_page = set(); used_sig = set(); used_val = set(); out = []; skip = collections.Counter()
val = lambda x: (x["n_px_canvas"], x["n_pure_black"], x["orient_coherence"])
def take(c, N, tag):
    ws = collections.Counter(); n = 0
    for x in c:
        if n >= N: break
        if sig(x) in used_sig: skip[tag, "同じ頁の組"] += 1; continue
        if x["cpg_path"] in used_page: skip[tag, "同じ頁から2行目"] += 1; continue
        if ws[W(x)] >= 2: skip[tag, "層で1作品 <= 2"] += 1; continue
        if val(x) in used_val: skip[tag, "値の組が同じ層(追補1)"] += 1; continue
        out.append(dict(stratum=tag, **x)); n += 1; ws[W(x)] += 1; used_sig.add(sig(x)); used_page.add(x["cpg_path"]); used_val.add(val(x))
order = lambda c: sorted(c, key=lambda x: (-f(x["orient_coherence"]), x["cpg_path"], int(x["index"])))
take(order(hc), 15, "H0")
print("前(登録どおり)の H:", [(x["name_group"], x["orient_coherence"], x["fill"], x["n_comp_ge400"]) for x in out])
print("  うち fill >= 0.5:", sum(float(x["fill"]) >= .5 for x in out), "/ n_comp_ge400 < 10:", sum(int(x["n_comp_ge400"] or 0) < 10 for x in out))
used_page.clear(); used_sig.clear(); used_val.clear(); out.clear(); skip.clear()
d_fill = [x for x in hc if float(x["fill"]) >= .5]; d_comp = [x for x in hc if float(x["fill"]) < .5 and int(x["n_comp_ge400"] or 0) < 10]
hc1 = [x for x in hc if float(x["fill"]) < .5 and int(x["n_comp_ge400"] or 0) >= 10]
print(f"追補1: H の候補 {len(hc)} -> {len(hc1)}(落とした: fill >= 0.5 {len(d_fill)} / n_comp_ge400 < 10(空を含む) {len(d_comp)})/ 後の候補で orient_coherence >= .95: {sum(f(x['orient_coherence']) >= .95 for x in hc1)}")
take(order(hc1), 15, "H")
Hk = {(x["cpg_path"], x["index"]) for x in out}
lc = sorted((x for x in vis if (x["cpg_path"], x["index"]) not in Hk), key=lambda x: (x["cpg_path"], int(x["index"])))
random.Random(20261223).shuffle(lc); take(lc, 15, "L")
print("引くときに飛ばした(層, 理由):", dict(skip))
for T in "HL":
    o = [x for x in out if x["stratum"] == T]; oc = sorted(f(x["orient_coherence"]) for x in o)
    print(f"{T}: fill {[x['fill'] for x in o]} / n_comp_ge400 {[x['n_comp_ge400'] for x in o]} / converge {[x['converge_score'] for x in o]}")
    print(f"{T}: {len(o)} 行 / 作品 {len({W(x) for x in o})} / 年 {sorted(collections.Counter(x['year'] for x in o).items())} / 名前の群 {dict(collections.Counter(x['name_group'] for x in o))} / orient_coherence {oc[0]:.4f}〜{oc[-1]:.4f} / 白 > 0 {sum(int(x['n_white'] or 0) > 0 for x in o)}")
fn = "data/cpg/q48_draw30_20261216.csv"
with open(fn, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
fo = "outbox/q48_draw30_images_order_20261216.csv"
with open(fo, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"])
    for i, x in enumerate(out, 1):
        w.writerow([f"q48_{i:02d}", "page", x["cpg_path"], "", "", "white"]); w.writerow([f"q48_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
print(fo, "行", 2 * len(out), hashlib.sha256(open(fo, "rb").read()).hexdigest())
