"""Q37(doc/q37_kuro_keshi_name_rule_registration_20261208.md): 母集団。名前の腕 NM = 層名が 縦・横 で始まる / 消し を含む / keshi を含む(大小無視)。
落とした層は理由別に印字(規律9)。答えは読まない。出力: data/q35/q37_population_20261208.csv"""
import csv, collections, glob, re
import duckdb
C = "/home/sh1/deepl/lineart-census/data/census_full/"
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
con.execute(f"create temp table w as select * from read_csv_auto('{C}white_column/white_column_layers_b*_20261122.csv', all_varchar=true)")
NM_SQL = "(regexp_matches(l.name,'^(縦|横)') or regexp_matches(l.name,'消し') or regexp_matches(lower(l.name),'keshi'))"
rows = con.execute(f"""
select l.page_path, l.layer_id, l.name, lc.ancestors, k.v_layer_kind, p.year, p.format, w.render_status, try_cast(w.n_drawn as bigint), try_cast(w.n_pure_black as bigint), try_cast(w.canvas_px as bigint)
from layers l join pages p using(page_path)
left join layer_colour lc on lc.page_path=l.page_path and lc.layer_id=l.layer_id
left join v_layer_kind k on k.page_path=l.page_path and k.layer_id=l.layer_id
left join w on w.page_path=l.page_path and cast(w.layer_id as bigint)=l.layer_id
where not l.folder and {NM_SQL}""").fetchall()
excl = {r["page_path"] for r in csv.DictReader(open(C + "author_exclusions.csv"))}
late = {r["page_path"] for r in csv.DictReader(open("data/census/page_file_copies_20261123.csv")) if r["earliest_in_group"] == "0"}
asked = set()
for f in ["data/census/q_effect_author_labels_20261128.csv", "data/census/q35_author_labels_20261207.csv"]:
    asked |= {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(f))}
for r in csv.DictReader(open("data/q35/q36_draw30_20261207.csv")): asked.add((r["page_path"], r["layer_id"]))
pat = re.compile(r"effect|成人修正|モザイク", re.I)
drop = collections.Counter(); out = []
for pp, lid, name, anc, kind, yr, fmt, st, nd, npb, cpx in rows:
    k = (pp, str(lid))
    if kind not in ("raster", "vector", "mask_fill"): drop["種別 " + str(kind)] += 1; continue
    if pp in excl: drop["恒久除外の頁"] += 1; continue
    if pp in late: drop["写しの組の遅い方の頁"] += 1; continue
    if pat.search(name or "") or pat.search(anc or ""): drop["名前・祖先が effect/成人修正/モザイク"] += 1; continue
    if k in asked: drop["作者の答えが在る・Q36 で引いた"] += 1; continue
    if st != "描いた" or not nd: drop[f"描いていない: {st}({fmt})"] += 1; continue
    out.append([pp, lid, name, yr, round(npb / nd, 4), round(nd / cpx, 5), nd])
print("名前の腕の層(フォルダーでない)", len(rows))
for k, v in sorted(drop.items(), key=lambda x: -x[1]): print(f"  落とした {k}: {v:,}")
print("母集団", len(out), "頁", len({o[0] for o in out}), "作品", len({"\\".join(o[0].split("\\")[:4]) for o in out}))
print("  名前", collections.Counter(re.sub(r"\d+$", "", o[2]).strip()[:8] for o in out).most_common(12))
print("  時期", sorted(collections.Counter(o[3] for o in out).items()))
nw = [o for o in out if o[3] >= "2020"]
print("  新 2020〜", len(nw), "作品", len({"\\".join(o[0].split("\\")[:4]) for o in nw}), collections.Counter(o[2] for o in nw).most_common(8))
print("  純黒 < .5", sum(o[4] < .5 for o in out), "/ 頁の 2% 以上", sum(o[5] >= .02 for o in out))
with open("data/q35/q37_population_20261208.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "layer_name", "year", "pure_black", "page_frac", "n_drawn"]); w.writerows(out)
