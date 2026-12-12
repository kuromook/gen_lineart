"""Q45 母集団: .cpg のフォルダー `黒消し` の直下の層 + 名前が二本消し・三本消しに完全一致の層。Q35 の門(描いた画素 ≥ 2,000・純黒 ≥ .5)を当て、落としたものを理由別に印字。
一覧 outbox/q45_cpg_kuro_keshi_ks_order_20261212.csv。印字 data/cpg/q45_population_print_20261212.txt"""
import csv, collections, hashlib, os
os.makedirs("data/cpg", exist_ok=True)
R = list(csv.DictReader(open("../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")))
fold = {(r["cpg_path"], r["index"]) for r in R if r["name"] == "黒消し" and r["ext"] == ".clf"}
drop = collections.Counter(); out = []
for r in R:
    inf = (r["cpg_path"], r["parent_index"]) in fold; nm = r["name"] in ("二本消し", "三本消し")
    if not (inf or nm): continue
    g = "folder" if inf else "name"
    if r["ext"] != ".cra": drop[(g, "ラスタでない " + r["ext"])] += 1; continue
    if r["cra_status"] != "読めた": drop[(g, "cra " + r["cra_status"])] += 1; continue
    n = int(r["n_px"] or 0); b = int(r["n_black"] or 0)
    if n < 2000: drop[(g, "描いた画素 < 2,000")] += 1; continue
    if b / n < .5: drop[(g, "純黒 < .5")] += 1; continue
    out.append(dict(cpg_path=r["cpg_path"], index=r["index"], file=r["file"], group=g, name_exact=int(nm), n_px=n, pure_black=round(b / n, 4)))
# 年をまたいだ写しの見込み: (作品以下の相対パス, index, 描いた画素) が同じ層は最も早い年代札だけ残す(暫定、基盤 12-10。.cpg の写しの列は census に無い)
seen = {}
for x in sorted(out, key=lambda x: x["cpg_path"].split("\\")[2]):
    k = ("\\".join(x["cpg_path"].split("\\")[3:]), x["index"], x["n_px"])
    if k in seen: drop[(x["group"], "年をまたいだ写しの見込み(遅い方)")] += 1; x["_dup"] = 1
    else: seen[k] = 1
out = [x for x in out if not x.get("_dup")]
print("純黒の割合の最小", min(x["pure_black"] for x in out), "(.cra は1ビットなので純黒の門は何も分けない)")
print("落とした:", {f"{k[0]}/{k[1]}": v for k, v in sorted(drop.items())})
for g in ("folder", "name"):
    o = [x for x in out if x["group"] == g]
    print(f"{g}: {len(o)} 層 / {len({x['cpg_path'] for x in o})} 頁 / {len({x['cpg_path'].split(chr(92))[3] for x in o})} 作品  名前一致 {sum(x['name_exact'] for x in o)}  年 {sorted(collections.Counter(x['cpg_path'].split(chr(92))[2] for x in o).items())}")
fn = "outbox/q45_cpg_kuro_keshi_ks_order_20261212.csv"
with open(fn, "w", newline="") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(fn, len(out), "行", hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
