"""Q35(doc/q35_kuro_keshi_outside_effect_names_registration_20261129.md): 発注の一覧。
名前・祖先が effect・成人修正・モザイクでない層のうち、純黒 ≥ .5・描いた画素 ≥ 2,000 の層。
列(census の白さの列 white_column・構造 DB)は census のもの。落とした層は理由別に印字(規律9)。
出力: outbox/q35_kuro_keshi_outside_names_order_20261129.csv(page_path, layer_id, pure_black, name_group)
"""
import csv, collections, glob, hashlib, re
import duckdb

C = "/home/sh1/deepl/lineart-census/data/census_full/"
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
con.execute(f"create temp table w as select * from read_csv_auto('{C}white_column/white_column_layers_b*_20261122.csv', all_varchar=true)")
rows = con.execute("""
select w.page_path, w.layer_id, w.render_status, l.name, lc.ancestors, k.v_layer_kind,
  try_cast(w.n_drawn as bigint), try_cast(w.n_pure_black as bigint)
from w left join layers l on l.page_path=w.page_path and l.layer_id=cast(w.layer_id as bigint)
left join layer_colour lc on lc.page_path=w.page_path and lc.layer_id=l.layer_id
left join v_layer_kind k on k.page_path=w.page_path and k.layer_id=l.layer_id
""").fetchall()

excl = {r["page_path"] for r in csv.DictReader(open(C + "author_exclusions.csv"))}
late = {r["page_path"] for r in csv.DictReader(open("data/census/page_file_copies_20261123.csv")) if r["earliest_in_group"] == "0"}
seen = set()  # 既に長方形の和の列が在る層(Q1〜Q3 の825層・Q3 の新しい対照・Q31 の一覧)
for f in [C + "q2_bar_run825_20261115/" + x for x in ["q2_bar_run825_layers_20261115.csv"]] + \
         [C + "q3_fresh_controls_columns_20261116/q3_fresh_controls_bar_layers_20261116.csv", "data/q31/q31_effect_bar_layers_20261127.csv"]:
    for f2 in glob.glob(f):
        seen |= {(r["page_path"], str(r["layer_id"])) for r in csv.DictReader(open(f2))}
print("既に列が在る層(読み込み)", len(seen))

pat = re.compile(r"effect|成人修正|モザイク", re.I)
lin = re.compile(r"線画|下絵|ラフ|rough|line", re.I)
KEEP = {"raster", "mask_fill", "vector"}
drop = collections.Counter(); out = []
for pp, lid, st, name, anc, kind, nd, npb in rows:
    if st != "描いた": drop["描いていない: " + (st or "空")] += 1; continue
    if pp in excl: drop["恒久除外の頁"] += 1; continue
    if kind not in KEEP: drop["種別 " + str(kind)] += 1; continue
    if pat.search(name or "") or pat.search(anc or ""): drop["名前・祖先が effect/成人修正/モザイク"] += 1; continue
    if not nd or nd < 2000: drop["描いた画素 < 2,000"] += 1; continue
    if npb / nd < 0.5: drop["純黒 < .5"] += 1; continue
    if pp in late: drop["写しの組の遅い方の頁"] += 1; continue
    if (pp, str(lid)) in seen: drop["既に列が在る"] += 1; continue
    out.append((pp, lid, round(npb / nd, 4), "線画・下絵・ラフ" if lin.search(name or "") else "その他"))
print("白さの列の層", len(rows))
for k, v in sorted(drop.items(), key=lambda x: -x[1]): print(f"  落とした {k}: {v:,}")
print("一覧", f"{len(out):,}", "/ 名前の群", dict(collections.Counter(o[3] for o in out)),
      "/ 純黒 ≥ .9", sum(1 for o in out if o[2] >= .9), "/ 頁", len({o[0] for o in out}))
# IC2(既知のセル、引く前に置く): Q33 の札の表から KS 1 の黒消し 8(作品フォルダーを回す)と KS 0 の「その他」1。
# 同じ器具で KS が同じに出るか(Q31 の列の再現)。一覧の本体とは name_group = IC2 で分ける
import random
lab = list(csv.DictReader(open("data/q31/q33_kc_ruling_labels_20261128.csv")))
rnd = random.Random(20261129); rnd.shuffle(lab)
ic, wd = [], collections.Counter()
for r in lab:
    if r["KS"] == "1" and r["author_label"] == "黒消し" and len([x for x in ic if x[4] == "1"]) < 8 and wd[r["work_dir"]] < 3:
        ic.append((r["page_path"], r["layer_id"], "", "IC2", "1")); wd[r["work_dir"]] += 1
ic += [(r["page_path"], r["layer_id"], "", "IC2", "0") for r in lab if r["KS"] == "0"]
print("IC2", len(ic), "期待 KS", collections.Counter(x[4] for x in ic), "作品", dict(wd))
out += [x[:4] for x in ic]
open("data/q35/q35_ic2_expected_20261129.csv", "w").write("page_path,layer_id,KS_expected\n" + "".join(f"{x[0]},{x[1]},{x[4]}\n" for x in ic))
fn = "outbox/q35_kuro_keshi_outside_names_order_20261129.csv"
with open(fn, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "pure_black", "name_group"]); w.writerows(out)
print("sha256", hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
