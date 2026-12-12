"""Q44 30行の抽選(登録 Q44)。O1 = orient_coherence ≥ .95。O1 1 15 / O1 0 15、1層1コマ、1作品2行まで、種 20261214。
各群: (a) 両群を持つ作品から 5行まで → (b) 〜2019 を 9行まで → (c) 残り。印字 data/q44/q44_draw_print_20261212.txt"""
import csv, random, collections, hashlib, os
os.makedirs("data/q44", exist_ok=True)
S = list(csv.DictReader(open("data/census/q43_panel_stats_20261211/q43_panel_stats_v1_20261211.csv")))
q43 = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q43/q43_draw30_20261211.csv"))}
lab = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/census/q43_labels_20261211/q_effect_author_panel_labels_v2_20261211.csv"))}
f = lambda x: float(x) if x not in ("", None) else None
drop = collections.Counter(); R = []
for r in S:
    k = (r["page_path"], r["layer_id"])
    if r["status"] != "計れた": drop["status " + r["status"]] += 1; continue
    if not f(r["n_ink_in"]): drop["コマの中の墨 0"] += 1; continue
    if f(r["n_ink_in"]) < .05 * f(r["n_ink_layer"]): drop["切れ端(層の墨の 5% 未満)"] += 1; continue
    if r["content_same_older"] == "1": drop["中身が同じ頁の古い方"] += 1; continue
    if k in q43 or k in lab: drop["Q43 で引いた層・札の在る層"] += 1; continue
    r["O1"] = int(f(r["orient_coherence"]) >= .95); r["P1"] = int(f(r["edge_touch_frac"]) >= .50)
    r["year"] = r["page_path"].split("\\")[2]; r["work"] = r["page_path"].split("\\")[3]; R.append(r)
old = lambda r: r["year"][:4] < "2020"
print("落とした:", dict(drop), "残り", len(R), "層", len({(r['page_path'], r['layer_id']) for r in R}))
for g in (1, 0):
    C = [r for r in R if r["O1"] == g]
    print(f"O1={g}: 行 {len(C)} 層 {len({(r['page_path'], r['layer_id']) for r in C})} 作品 {len({r['work'] for r in C})} 〜2019 {sum(map(old, C))} P1=1 {sum(r['P1'] for r in C)} 非表示 {sum(r['hidden_self_or_ancestor'] == '1' for r in C)}")
both = {r["work"] for r in R if r["O1"] == 1} & {r["work"] for r in R if r["O1"] == 0}
print("両群を持つ作品", len(both))
rng = random.Random(20261214); used = set(); pw = collections.Counter(); out = []
for g, name in ((1, "O1"), (0, "O0")):
    C = sorted([r for r in R if r["O1"] == g], key=lambda r: (r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])); rng.shuffle(C)
    got = []; ph = collections.Counter()
    def take(ok, stop, phase):
        for cap in (1, 2):
            for r in C:
                if stop() or len(got) >= 15: return
                if not ok(r): continue
                k = (r["page_path"], r["layer_id"])
                if k in used or pw[r["work"]] >= cap: continue
                used.add(k); pw[r["work"]] += 1; got.append(dict(r, group=name)); ph[phase] += 1
    take(lambda r: r["work"] in both, lambda: ph["両群の作品"] >= 5, "両群の作品")
    take(old, lambda: sum(map(old, got)) >= 9, "〜2019")
    take(lambda r: True, lambda: len(got) >= 15, "残り")
    out += got
    print(name, "引いた", len(got), "段ごと", dict(ph), "〜2019", sum(map(old, got)), "両群の作品の行", sum(r["work"] in both for r in got), "P1=1", sum(r["P1"] for r in got))
wb = {r["work"] for r in out if r["group"] == "O1"} & {r["work"] for r in out if r["group"] == "O0"}
print("30行の中で両群を持つ作品", len(wb), sorted(wb))
for i, r in enumerate(out, 1): r["q"] = f"q44_{i:02d}"
cols = ["q", "group", "page_path", "layer_id", "panel_layer_id", "comp_idx", "panel_bbox", "mask_png", "year", "work", "n_ink_in", "n_ink_layer", "orient_coherence", "O1", "edge_touch_frac", "P1", "hidden_self_or_ancestor"]
fn = "data/q44/q44_draw30_20261212.csv"
with open(fn, "w", newline="") as fo: w = csv.DictWriter(fo, cols, extrasaction="ignore"); w.writeheader(); w.writerows(out)
print("行", len(out), "作品", len(pw), fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
