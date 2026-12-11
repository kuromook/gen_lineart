"""Q43 30行の抽選(登録 Q43)。A = P1 1 15 / B = P1 0 15。1層1コマ、1作品2行まで、種 20261212、2020〜 を先に(各群の半分まで)。"""
import csv, random, collections, hashlib
S = list(csv.DictReader(open("data/census/q43_panel_stats_20261211/q43_panel_stats_v1_20261211.csv")))
f = lambda x: float(x) if x not in ("", None) else None
drop = collections.Counter(); R = []
for r in S:
    if not f(r["n_ink_in"]): drop["コマの中の墨 0"] += 1; continue
    if f(r["n_ink_in"]) < .05 * f(r["n_ink_layer"]): drop["切れ端(層の墨の 5% 未満)"] += 1; continue
    if r["content_same_older"] == "1": drop["中身が同じ頁の古い方"] += 1; continue
    r["P1"] = int(f(r["edge_touch_frac"]) >= .50); r["year"] = r["page_path"].split("\\")[2]; r["work"] = r["page_path"].split("\\")[3]; R.append(r)
print("落とした:", dict(drop), "残り", len(R), "層", len({(r['page_path'], r['layer_id']) for r in R}))
for g in (1, 0):
    C = [r for r in R if r["P1"] == g]
    print(f"P1={g}: 行 {len(C)} 層 {len({(r['page_path'], r['layer_id']) for r in C})} 作品 {len({r['work'] for r in C})} 2020〜 {sum(r['year'][:4] >= '2020' for r in C)} 非表示 {sum(r['hidden_self_or_ancestor'] == '1' for r in C)}")
rng = random.Random(20261212); used = set(); pw = collections.Counter(); out = []
for g, name in ((1, "A"), (0, "B")):
    C = sorted([r for r in R if r["P1"] == g], key=lambda r: (r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])); rng.shuffle(C)
    got = []
    for phase, lim in (("2020〜", 7), ("全部", 15)):
        for cap in (1, 2):
            for r in C:
                if len(got) >= lim: break
                if phase == "2020〜" and r["year"][:4] < "2020": continue
                k = (r["page_path"], r["layer_id"])
                if k in used or pw[r["work"]] >= cap: continue
                used.add(k); pw[r["work"]] += 1; got.append(dict(r, group=name))
    out += got; print(name, "引いた", len(got), "2020〜", sum(r["year"][:4] >= "2020" for r in got))
for i, r in enumerate(out, 1): r["q"] = f"q43_{i:02d}"
cols = ["q", "group", "page_path", "layer_id", "panel_layer_id", "comp_idx", "panel_bbox", "mask_png", "year", "work", "n_ink_in", "n_ink_layer", "edge_touch_frac", "P1", "hidden_self_or_ancestor"]
fn = "data/q43/q43_draw30_20261211.csv"
with open(fn, "w", newline="") as fo: w = csv.DictWriter(fo, cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)
print("行", len(out), "作品", len(pw), fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
