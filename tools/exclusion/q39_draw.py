"""Q39(doc/q39_back_tone_outside_names_registration_20261209.md): 母集団・IC2・30行(A 20 / B 5 / C 5)。
列は census(白さの列・構造 DB・札の表)。落とした層は理由別に印字(規律9)。出力 data/q39/q39_draw30_20261209.csv"""
import duckdb, csv, collections, random, re, hashlib, glob
C = "/home/sh1/deepl/lineart-census/data/census_full/"
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
con.execute(f"""create temp table w as select page_path, cast(layer_id as bigint) layer_id, render_status rs, cast(canvas_px as double) c,
 cast(n_drawn as double) nd, cast(n_white as double) nw, cast(n_pure_black as double) pb from read_csv_auto('{C}white_column/white_column_layers_b*_20261122.csv', all_varchar=true)""")
rows = con.sql("""
with t as (select l.*, k.v_layer_kind kind,
  (select b.layer_id from layers b where b.page_path=l.page_path and b.parent_id is not distinct from l.parent_id and b.clip_raw=0 and b.order_in_parent<l.order_in_parent order by b.order_in_parent desc limit 1) base_id
  from layers l join v_layer_kind k using(page_path, layer_id) where l.page_path like '%.clip' and not l.folder)
select t.page_path, t.layer_id, t.name, t.kind, t.clip_raw<>0 clip, w.rs, w.nd/w.c pf, w.pb/nullif(w.nd,0) pbs, wb.nw/nullif(wb.nd,0) bws
from t join w on w.page_path=t.page_path and w.layer_id=t.layer_id
left join w wb on wb.page_path=t.page_path and wb.layer_id=t.base_id""").fetchall()
excl = {r["page_path"] for r in csv.DictReader(open(C + "author_exclusions.csv"))}
late = {r["page_path"] for r in csv.DictReader(open("data/census/page_file_copies_20261123.csv")) if r["earliest_in_group"] == "0"}
k2 = lambda r: (r["page_path"], str(r["layer_id"]))
bt = {k2(r) for r in csv.DictReader(open("data/census/back_tone_20261209/back_tone_name_rule_layers_v2_20261209.csv"))}
kk = {k2(r) for r in csv.DictReader(open("data/census/kk_labels_20261209/kk_name_rule_layers_v2_20261209.csv"))}
lab = set()
for f in ["data/census/q35_author_labels_20261207.csv", "data/census/kk_labels_20261209/kk_author_labels_q36_q38_20261209.csv", C + "q31/q_effect_author_labels_20261128.csv"]:
    lab |= {k2(r) for r in csv.DictReader(open(f))}
def S1(r): return r["kind"] == "raster" and r["clip"] and r["bws"] is not None and r["bws"] >= .9 and r["pbs"] is not None and r["pbs"] >= .9 and r["pf"] >= .02
cols = ["page_path", "layer_id", "name", "kind", "clip", "rs", "pf", "pbs", "bws"]
rows = [dict(zip(cols, x)) for x in rows]
print("白さの列 × .clip の層(フォルダーでない)", len(rows))
# IC2
named = [r for r in rows if (r["page_path"], str(r["layer_id"])) in bt]
print("IC2: 名前の裁定の .clip 層", len(named), "うち S1 1", sum(S1(r) for r in named), "(期待 ≥ 240)")
drop = collections.Counter(); pop = []
for r in rows:
    k = (r["page_path"], str(r["layer_id"]))
    if r["rs"] != "描いた": drop["描いていない: " + (r["rs"] or "空")] += 1; continue
    if r["page_path"] in excl: drop["恒久除外の頁"] += 1; continue
    if r["page_path"] in late: drop["写しの組の遅い方"] += 1; continue
    if k in bt: drop["名前の裁定(背面処理)"] += 1; continue
    if k in kk: drop["名前の裁定(黒消し)"] += 1; continue
    if k in lab: drop["作者の札が在る"] += 1; continue
    pop.append(r)
print("落とした(理由別)", dict(drop)); print("母集団", len(pop))
yr = lambda pp: pp.split("\\")[2]; wd = lambda pp: pp.split("\\")[3]
new = lambda pp: yr(pp)[:4] >= "2020"
A = [r for r in pop if S1(r)]
B = [r for r in pop if r["kind"] == "raster" and r["clip"] and r["bws"] is not None and r["bws"] >= .9 and not S1(r)]
Cc = [r for r in pop if r["kind"] == "raster" and not r["clip"] and r["pbs"] is not None and r["pbs"] >= .9 and r["pf"] >= .02]
for g, L in [("A", A), ("B", B), ("C", Cc)]:
    print(g, len(L), "新", sum(new(r["page_path"]) for r in L), "作品", len({wd(r["page_path"]) for r in L}))
print("A の名前(上位)", collections.Counter(r["name"] for r in A).most_common(25))
rnd = random.Random(20261209)
def draw(L, n, used_pages):
    L = sorted(L, key=lambda r: (r["page_path"], r["layer_id"])); rnd.shuffle(L)
    out = []; per = collections.Counter()
    for cap in (1, 2):
        for r in L:
            if len(out) >= n: break
            if r in out or r["page_path"] in used_pages or per[wd(r["page_path"])] >= cap: continue
            out.append(r); per[wd(r["page_path"])] += 1; used_pages.add(r["page_path"])
    return out
used = set(); pick = [("A", r) for r in draw(A, 20, used)] + [("B", r) for r in draw(B, 5, used)] + [("C", r) for r in draw(Cc, 5, used)]
fn = "data/q39/q39_draw30_20261209.csv"
with open(fn, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["q", "group", "page_path", "layer_id", "name", "year", "work", "page_frac", "pure_black", "base_white", "clip"])
    for i, (g, r) in enumerate(pick, 1):
        wr.writerow([f"q39_{i:02d}", g, r["page_path"], r["layer_id"], r["name"], yr(r["page_path"]), wd(r["page_path"]), round(r["pf"], 4), round(r["pbs"], 3), None if r["bws"] is None else round(r["bws"], 3), int(r["clip"])])
for g, r in pick: print(g, yr(r["page_path"]), wd(r["page_path"]), r["name"][:16], "頁", round(r["pf"], 3), "純黒", round(r["pbs"], 3))
print("30行: ", collections.Counter(g for g, _ in pick), "新", sum(new(r["page_path"]) for _, r in pick), "頁", len({r["page_path"] for _, r in pick}))
print(fn, "sha256", hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
