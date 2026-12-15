"""Q48 母集団: .cpg の中身のある .cra で、どの札も無い層(a 札 v4 = 1・背面処理・黒消し・描き文字の札を除く、census 写しの組 v1 の遅い方を除く、恒久除外を除く)。
落としたものを理由別に印字。名前の群(線画系 / レイヤー* / 他)・年・表示を印字。鍵 data/cpg/q48_population_keys_20261215.csv(統計量の発注の一覧の元)"""
import csv, collections, hashlib
C = "../lineart-census/data/census_full/"
rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))
R = rd(C + "cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"); byk = {(r["cpg_path"], r["index"]): r for r in R}
a4 = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(C + "cs_v3/cpg_a_verdict_v4_20261201.csv")}
lab = {}
for nm, f in (("背面処理", "cpg_back_tone_labels_v1_20261212.csv"), ("黒消し", "cpg_kuro_keshi_labels_v1_20261213.csv"), ("描き文字", "cpg_kakimoji_labels_v1_20261215.csv")):
    for r in rd(C + "cs_v3/" + f): lab.setdefault((r["cpg_path"], r["index"]), nm)
cp = {r["cpg_path"]: r["earliest_in_group"] for r in rd(C + "cs_v3/cpg_page_file_copies_v1_20261213.csv")}
exc = {r["page_path"] for r in rd(C + "author_exclusions.csv")}
def hidden(r):
    while r:
        if r["visible"] not in ("1", "True", "true"): return 1
        r = byk.get((r["cpg_path"], r["parent_index"])) if r["parent_index"] not in ("", "-1") else None
    return 0
drop = collections.Counter(); out = []
for r in R:
    if r["ext"] != ".cra": continue
    k = (r["cpg_path"], r["index"])
    if r["cra_status"] != "読めた": drop["cra " + r["cra_status"]] += 1; continue
    if int(r["n_px_canvas"] or 0) == 0: drop["画布の内の画素 0"] += 1; continue
    if a4.get(k) == "1": drop["a 札 v4 = 1"] += 1; continue
    if k in lab: drop["札が在る(" + lab[k] + ")"] += 1; continue
    if r["cpg_path"] in exc: drop["恒久除外の頁"] += 1; continue
    if cp.get(r["cpg_path"]) == "0": drop["バイト同一の写しの遅い方(census v1)"] += 1; continue
    nm = r["name"].strip()
    out.append(dict(cpg_path=r["cpg_path"], index=r["index"], file=r["file"], name=r["name"], name_group="線画系" if "線画" in nm else ("レイヤー*" if nm.startswith("レイヤー") else "他"),
                    year=r["cpg_path"].split("\\")[2], work=r["cpg_path"].split("\\")[3], n_px_canvas=int(r["n_px_canvas"]), hidden_self_or_ancestor=hidden(r)))
print(".cra の層", sum(r["ext"] == ".cra" for r in R), "/ 落とした(理由別):", dict(drop))
print(f"残り {len(out)} 層 / {len({x['cpg_path'] for x in out})} 頁 / 作品 {len({(x['year'], x['work']) for x in out})}")
print("名前の群", dict(collections.Counter(x["name_group"] for x in out)), "/ 非表示(自身か祖先)", sum(x["hidden_self_or_ancestor"] for x in out))
print("年", sorted(collections.Counter(x["year"] for x in out).items()))
print("名前の上位", collections.Counter(x["name"] for x in out).most_common(25))
fn = "data/cpg/q48_population_keys_20261215.csv"
with open(fn, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest())
