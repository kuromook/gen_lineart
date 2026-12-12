"""Q45 追補3: 母集団の写しの同定を census の .cpg の頁のファイルの写しの組 v1(バイト同一)に替える。
暫定の規則(相対パス・index・画素が同じ遅い方)で落とした 140 を戻し、census の表で遅い方を落とす。前後を名前を付けて印字(規律9)。
統計量は 367層の分しか無いので、v2 の母集団のうち統計量の無い層を数える。"""
import csv, collections
R = list(csv.DictReader(open("../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv", encoding="utf-8")))
cp = {r["cpg_path"]: r for r in csv.DictReader(open("data/census/cpg_page_file_copies_20261213/cpg_page_file_copies_v1_20261213.csv", encoding="utf-8"))}
v1 = {(r["cpg_path"], r["index"]) for r in csv.DictReader(open("outbox/q45_cpg_kuro_keshi_ks_order_20261212.csv", encoding="utf-8"))}
fold = {(r["cpg_path"], r["index"]) for r in R if r["name"] == "黒消し" and r["ext"] == ".clf"}
gate = []
for r in R:
    inf = (r["cpg_path"], r["parent_index"]) in fold; nm = r["name"] in ("二本消し", "三本消し")
    if not (inf or nm): continue
    n = int(r["n_px"] or 0)
    if r["ext"] != ".cra" or r["cra_status"] != "読めた" or n < 2000 or int(r["n_black"] or 0) / n < .5: continue
    gate.append(((r["cpg_path"], r["index"]), "folder" if inf else "name"))
print("門を通った層(写しを落とす前)", len(gate))
drop = collections.Counter(); v2 = []
for k, g in gate:
    c = cp.get(k[0])
    if c is None: drop[(g, "写しの表に頁が無い")] += 1; continue
    if c["excluded_reason"]: drop[(g, "写しの表で外した頁: " + c["excluded_reason"][:30])] += 1; continue
    if c["earliest_in_group"] == "0": drop[(g, "バイト同一の写しの遅い方")] += 1; continue
    v2.append((k, g))
print("落とした(census 写しの組 v1):", {f"{a}/{b}": n for (a, b), n in sorted(drop.items())})
s2 = {k for k, _ in v2}
print(f"v1(暫定の規則)367 → v2(census の表){len(v2)}: folder {sum(g=='folder' for _,g in v2)} / name {sum(g=='name' for _,g in v2)}")
print("  v1 に在って v2 に無い(census の表で遅い方)", len(v1 - s2))
print("  v2 に在って v1 に無い(暫定の規則で落としたがバイト同一ではない → 統計量が無い)", len(s2 - v1))
miss = sorted(s2 - v1)
for k in miss[:20]: print("   ", k)
open("data/cpg/q45_population_v2_keys_20261213.csv", "w", encoding="utf-8").write("cpg_path,index,group,has_stats\n" + "".join(f"{k[0]},{k[1]},{g},{int(k in v1)}\n" for k, g in v2))
