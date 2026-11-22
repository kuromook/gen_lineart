"""Q12 採点(登録 doc/q12_frame_layer_id_registration_20261122.md、追補2〜4)。腕の定義は q12_draw20.py と同じ。
頁ごとに腕の言う層の集合と作者の答えを比べる。採点から外す答え: 表示した層の中に枠は無い / 完成原稿でない / どれでもない / 分からない(数を印字)。
「この頁に枠は無い」「枠は絵と一体」は空集合。誤検出 = 作者が枠と言わない層を枠と言った頁。
"""
import csv, json, hashlib
from collections import Counter, defaultdict
D = "data/census/"
A = "data/frames/q12_hearing/q12_frame_layers_20261122_answers.jsonl"
CHK = D + "q12_trial20_images_check_20261122.csv"
for p in (A, CHK, D + "q_frame_likeness_layers_20261121.csv", "data/frames/q12_draw20_20261122.csv"):
    print("sha256", p.split("/")[-1], hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])
f = lambda x: float(x) if x else 0
af1 = lambda r: f(r["long_axis_frac"]) + f(r["long_slant_frac"]) >= 0.6 and f(r["n_closed_k15"]) >= 2 and f(r["pure_black_frac"]) >= 0.9
an = lambda r: r["cand_cls"] == "名前の候補(コマN・枠型)"
q2p = {r["q"]: r["page_path"] for r in csv.DictReader(open(CHK)) if r["kind"] == "page"}
shown = defaultdict(set)
for r in csv.DictReader(open(CHK)):
    if r["kind"] == "layer": shown[r["q"]].add(r["layer_id"])
draw = {r["page_path"]: r for r in csv.DictReader(open("data/frames/q12_draw20_20261122.csv"))}
L = defaultdict(list)
for r in csv.DictReader(open(D + "q_frame_likeness_layers_20261121.csv")):
    if r["set"] == "main": L[r["page_path"]].append(r)
ans = {}
for l in open(A):
    r = json.loads(l); ans[r["item_id"]] = r  # 最新の行(選び直しは 0)
EXCL = {"not_shown", "not_finished", "__none__", "__unknown__"}
print("\n答え:", dict(Counter(a["value"] for a in ans.values())))
print("採点から外す:", dict(Counter(a["value"] for a in ans.values() if a["value"] in EXCL)) or 0)
arms = {"A0": lambda r: False, "AN": an, "AF1": af1, "AF1∪AN": lambda r: an(r) or af1(r)}
res = {k: Counter() for k in arms}
print("\n| q | セル | 札 | 作者 | AN | AF1 | 腕の層のうち見せていない層 |")
for q in sorted(ans):
    a = ans[q]; p = q2p[q]; lay = L[p]
    truth = None if a["value"] in EXCL else {x[1:] for x in (a.get("picked") or [])}
    sets = {k: {r["layer_id"] for r in lay if fn(r)} for k, fn in arms.items()}
    hidden = sorted((sets["AF1∪AN"]) - shown[q])
    tag = "外す(" + a["value"] + ")" if truth is None else ("{" + ",".join(sorted(truth)) + "}" if truth else "空(" + a["value"] + ")")
    print(f"| {q} | {draw[p]['cell']} | {draw[p]['year_label']} | {tag} | {sorted(sets['AN'])} | {sorted(sets['AF1'])} | {hidden or ''} |")
    if truth is None: continue
    for k, s in sets.items():
        res[k]["頁"] += 1; res[k]["正"] += s == truth; res[k]["誤り"] += s != truth
        res[k]["誤検出の頁"] += bool(s - truth); res[k]["取りこぼしの頁"] += bool(truth - s)
print("\n| 腕 | 採点した頁 | 正 | 誤り | 誤検出の頁 | 取りこぼしの頁 |")
for k, c in res.items():
    print(f"| {k} | {c['頁']} | {c['正']} | {c['誤り']} | {c['誤検出の頁']} | {c['取りこぼしの頁']} |")
an_, a1 = res["AN"], res["AF1"]
c1 = a1["誤り"] < an_["誤り"] and a1["誤検出の頁"] <= an_["誤検出の頁"]
print(f"\nC1(AF1 の誤り < AN の誤り かつ AF1 の誤検出 ≤ AN の誤検出): {'満たす' if c1 else ('誤りが等しい → 判定保留' if a1['誤り'] == an_['誤り'] else '満たさない')}")
print("セル別(AN / AF1 の正):")
for cell in ("AN+AF1+", "AN+AF1-", "AN-AF1+", "AN-AF1-"):
    qs = [q for q in ans if draw[q2p[q]]["cell"] == cell and ans[q]["value"] not in EXCL]
    def ok(fn, q): return {r["layer_id"] for r in L[q2p[q]] if fn(r)} == {x[1:] for x in (ans[q].get("picked") or [])}
    print(f"  {cell}: 頁 {len(qs)} / AN 正 {sum(ok(an, q) for q in qs)} / AF1 正 {sum(ok(af1, q) for q in qs)}")
print("名前の候補だけで入った頁(清書の層なし)のうち採点した頁:", sum(1 for q in ans if ans[q]["value"] not in EXCL and draw[q2p[q]]["has_line_layer_with_px"] != "1"))
