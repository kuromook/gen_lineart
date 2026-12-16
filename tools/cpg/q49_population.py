"""Q49 母集団: .cpg のフォルダー `前面処理` の直下で、名前が `レイヤー` に完全一致する層(黒消しかを作者に聞く)。Q47 の器具から。落としたものを理由別に印字(規律9)。
門: .cra・読めた・画布の内の画素 ≥ 500 / a 札 v4 = 1 / 恒久除外の頁 / census の写しの組 v1 で遅い方(バイト同一)。表示は自身と祖先を印(落とさない)。
Q47・Q48 で作者が答えた層は「答えが在る」で落とす。群: A = 完全一致 `レイヤー` / 参考 S = 前後の空白を削れば一致(引かない)。
印字 data/cpg/q49_population_print_20261216.txt / 鍵 data/cpg/q49_population_keys_20261216.csv"""
import csv, collections, hashlib
C = "../lineart-census/data/census_full/"
rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))
R = rd(C + "cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
byk = {(r["cpg_path"], r["index"]): r for r in R}
a4 = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(C + "cs_v3/cpg_a_verdict_v4_20261201.csv")}
cp = {r["cpg_path"]: r for r in rd(C + "cs_v3/cpg_page_file_copies_v1_20261213.csv")}
exc = {r["page_path"] for r in rd(C + "author_exclusions.csv")}
other = set()
for f in ("cpg_back_tone_labels_v1_20261212.csv", "cpg_kuro_keshi_labels_v1_20261213.csv", "cpg_kakimoji_labels_v1_20261215.csv"):
    other |= {(r["cpg_path"], r["index"]) for r in rd(C + "cs_v3/" + f)}
import glob
done = {}
for f, tag in (("outbox/q47_cpg_author_labels_20261215.csv", "Q47"), ("outbox/q48_cpg_author_labels_20261216.csv", "Q48")):
    for r in rd(f): done[(r["cpg_path"], r["index"])] = (tag, r["author_value"])
def hidden(r):
    while r:
        if r["visible"] not in ("1", "True", "true"): return 1
        r = byk.get((r["cpg_path"], r["parent_index"])) if r["parent_index"] not in ("", "-1", None) else None
    return 0
drop = collections.Counter(); out = []
fold = {(r["cpg_path"], r["index"]) for r in R if r["name"] == "前面処理" and r["ext"] == ".clf"}
def grp(r):
    if (r["cpg_path"], r["parent_index"]) not in fold: return None
    if r["name"] == "レイヤー": return "A"
    if r["name"].strip() == "レイヤー": return "S"
    return None
cand = [r for r in R if grp(r) and r["ext"] != ".clf"]
print("フォルダー `前面処理`", len(fold), "/ 直下で名前 レイヤー(フォルダーでない)", len(cand), dict(collections.Counter(grp(r) for r in cand)))
for r in cand:
    g = grp(r)
    k = (r["cpg_path"], r["index"])
    if r["ext"] != ".cra": drop[g, "ラスタでない " + r["ext"]] += 1; continue
    if r["cra_status"] != "読めた": drop[g, "cra " + r["cra_status"]] += 1; continue
    n = int(r["n_px_canvas"] or 0)
    if n == 0: drop[g, "画布の内の画素 0(空)"] += 1; continue
    if n < 500: drop[g, "画布の内の画素 < 500"] += 1; continue
    if a4.get(k) == "1": drop[g, "a 札 v4 = 1"] += 1; continue
    if r["cpg_path"] in exc: drop[g, "恒久除外の頁"] += 1; continue
    c = cp.get(r["cpg_path"], {})
    if c.get("earliest_in_group") == "0": drop[g, "バイト同一の写しの遅い方(census v1)"] += 1; continue
    if k in other: drop[g, "背面処理・黒消し・描き文字の札が在る"] += 1; continue
    if k in done: drop[g, "Q47・Q48 で作者の答えが在る " + "/".join(done[k])] += 1; continue
    out.append(dict(group=g, name=r["name"], cpg_path=r["cpg_path"], index=r["index"], file=r["file"], year=r["cpg_path"].split("\\")[2], work=r["cpg_path"].split("\\")[3],
                    n_px_canvas=n, n_white=int(r["n_white"] or 0), hidden_self_or_ancestor=hidden(r), copy_shared=c.get("excluded_reason", "")))
print("落とした(群, 理由):", dict(drop))
for G in "AS":
    o = [x for x in out if x["group"] == G]
    print(f"[{G}] {len(o)} 層 / {len({x['cpg_path'] for x in o})} 頁 / 作品 {len({(x['year'], x['work']) for x in o})} / 年 {sorted(collections.Counter(x['year'] for x in o).items())} / 名前 {collections.Counter(x['name'] for x in o).most_common(4)}")
    print("   作品ごと", sorted(collections.Counter(x["year"] + "/" + x["work"] for x in o).items()))
print(f"残り {len(out)} 層 / {len({x['cpg_path'] for x in out})} 頁 / {len({(x['year'], x['work']) for x in out})} 作品(年 × 作品)")
print("年", sorted(collections.Counter(x["year"] for x in out).items()))
print("作品ごと", sorted(collections.Counter(x["year"] + "/" + x["work"] for x in out).items()))
print("自身か祖先が非表示", sum(x["hidden_self_or_ancestor"] for x in out), "/ 白の画素 > 0", sum(x["n_white"] > 0 for x in out), "/ 頁フォルダー共有", sum(bool(x["copy_shared"]) for x in out))
fn = "data/cpg/q49_population_keys_20261216.csv"
with open(fn, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
