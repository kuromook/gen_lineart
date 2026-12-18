"""Q50 機械の札(頁ごとの裁定の初期値)。.cpg の中身のある .cra 全部に、先に決めた順で1つの札を付ける。
登録 doc/q50_cpg_page_ruling_ui_plan_20261218.md。順(上が勝つ):
 1 作者の札(census author_labels の Q45〜Q49・namecheck12。同じ層に複数なら最新の便)→ 出所 author
 2 裁定の札: 黒消し v2 / 背面処理 v1 / 描き文字 v1 → 出所 ruling
 3 Q48 の統計量で 効果線 の推し: orient_coherence >= .95 かつ fill < 0.5 かつ n_comp_ge400 >= 10(Q48 追補1 の H の候補の門 + Q44 の線 .95)→ 出所 stats
 4 それ以外 → 絵(出所 default)
門: .cra・読めた・画布の内の画素 > 0 / a 札 v4 = 1 を落とす / 恒久除外の頁 / census の写しの組 v1 の遅い方。落とした数は理由別に印字(規律9)。
出力 data/cpg/q50_machine_labels_20261218.csv"""
import csv, collections, hashlib, glob, os
C = "../lineart-census/data/census_full/"
rd = lambda f: list(csv.DictReader(open(f, encoding="utf-8")))
R = rd(C + "cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
byk = {(r["cpg_path"], r["index"]): r for r in R}
a4 = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(C + "cs_v3/cpg_a_verdict_v4_20261201.csv")}
cp = {r["cpg_path"]: r["earliest_in_group"] for r in rd(C + "cs_v3/cpg_page_file_copies_v1_20261213.csv")}
exc = {r["page_path"] for r in rd(C + "author_exclusions.csv")}
VAL = {"picture": "絵", "kuro_keshi": "黒消し", "kakimoji_motion": "描き文字・動きの線", "effect": "効果線", "other": "その他", "__none__": "その他"}
NORM = {"背面処理のトーン": "背面処理トーン", "どれでもない": "その他"}  # 便ごとの札の名を画面のボタンの名へ
auth = {}
for f in sorted(glob.glob(C + "cs_v3/author_labels/*.csv")):  # 名前の順 = 便の順(namecheck12 → q45 → … → q49)
    for r in rd(f):
        v = r.get("author_value", ""); lab = VAL.get(v) or r.get("author_label", ""); lab = NORM.get(lab, lab)
        if v in ("__unknown__",) or not lab: continue
        auth[(r["cpg_path"], r["index"])] = (lab, os.path.basename(f).split("_author")[0])
rule = {}
for f, lab in (("cs_v3/cpg_back_tone_labels_v1_20261212.csv", "背面処理トーン"), ("cs_v3/cpg_kakimoji_labels_v1_20261215.csv", "描き文字・動きの線")):
    for r in rd(C + f): rule[(r["cpg_path"], r["index"])] = lab
for r in rd("data/census/cpg_kuro_keshi_labels_v2_20261216.csv"): rule[(r["cpg_path"], r["index"])] = "黒消し"
st = {}
for r in rd("data/census/q48_cpg_layer_stats_20261215/q48_cpg_layer_stats_20261215.csv"):
    try:
        fill = int(r["n_ink"]) / (int(r["canvas_w"]) * int(r["canvas_h"])) / max(float(r["ink_bbox_frac"]), 1e-9)
        st[(r["cpg_path"], r["index"])] = float(r["orient_coherence"]) >= .95 and fill < .5 and int(r["n_comp_ge400"] or 0) >= 10
    except ValueError: st[(r["cpg_path"], r["index"])] = False
def hidden(r):
    while r:
        if r["visible"] not in ("1", "True", "true"): return 1
        r = byk.get((r["cpg_path"], r["parent_index"])) if r["parent_index"] not in ("", "-1", None) else None
    return 0
drop = collections.Counter(); out = []
for r in R:
    if r["ext"] != ".cra": continue
    k = (r["cpg_path"], r["index"])
    if r["cra_status"] != "読めた": drop["cra " + r["cra_status"]] += 1; continue
    if int(r["n_px_canvas"] or 0) == 0: drop["画布の内の画素 0"] += 1; continue
    if a4.get(k) == "1": drop["a 札 v4 = 1"] += 1; continue
    if r["cpg_path"] in exc: drop["恒久除外の頁"] += 1; continue
    if cp.get(r["cpg_path"]) == "0": drop["写しの遅い方(census v1)"] += 1; continue
    if k in auth: lab, src = auth[k][0], "author:" + auth[k][1]
    elif k in rule: lab, src = rule[k], "ruling"
    elif st.get(k): lab, src = "効果線", "stats"
    else: lab, src = "絵", "default"
    p = r["cpg_path"].split("\\")
    out.append(dict(cpg_path=r["cpg_path"], index=r["index"], file=r["file"], name=r["name"], year=p[2], work=p[3], n_px_canvas=r["n_px_canvas"], n_white=r["n_white"] or "0",
                    hidden_self_or_ancestor=hidden(r), machine_label=lab, machine_source=src.split(":")[0], machine_source_detail=src))
print("落とした(理由):", dict(drop))
print(f"層 {len(out)} / 頁 {len({x['cpg_path'] for x in out})} / 作品 {len({(x['year'], x['work']) for x in out})}")
print("札 × 出所:", sorted(collections.Counter((x["machine_label"], x["machine_source"]) for x in out).items()))
print("年:", sorted(collections.Counter(x["year"] for x in out).items()), "/ 非表示", sum(x["hidden_self_or_ancestor"] for x in out))
fn = "data/cpg/q50_machine_labels_20261218.csv"
with open(fn, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
