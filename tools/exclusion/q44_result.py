"""Q44 結果(登録 + 追補1〜2)。O1(主)・P1・N0。主の値(分母2つ)、時期・作品、2群の balanced accuracy、NC1〜NC3、C1・C1b。
印字 data/q44/q44_result_print_20261212.txt"""
import json, collections
arm = {r["id"]: r for r in json.load(open("data/frames/q44_hearing/arm_log.json"))}
ans = {}
for l in open("data/frames/q44_hearing/q44_effect_orient_coherence_20261212_answers.jsonl"):
    a = json.loads(l); ans[a["item_id"]] = a
assert set(ans) == set(arm)
old = lambda r: r["year"][:4] < "2020"
unk = lambda a: a["value"] in ("__unknown__", "__none__", None)
E = lambda i: ans[i]["value"] == "effect"
print("## 答えの内訳(群 × 答え)")
for g in ("O1", "O0"): print(g, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["group"] == g)))
print("\n## 一言・分からないの行")
for i in sorted(arm):
    if ans[i]["comment"] or unk(ans[i]): print(" ", i, arm[i]["q"], arm[i]["group"], arm[i]["year"], arm[i]["work"], ans[i]["label"], "/", ans[i]["comment"], f"oc {float(arm[i]['orient_coherence']):.3f} edge {float(arm[i]['edge_touch_frac']):.2f}")
def rate(ids):
    k = [i for i in ids if not unk(ans[i])]; e = sum(E(i) for i in ids); return e, len(k), len(ids)
print("\n## 主の値: O1 の群ごとに効果線と答えた割合 (i) 分からない等を除く / (ii) 全行")
R = {}
for g in ("O1", "O0"):
    e, ni, nii = rate([i for i in arm if arm[i]["group"] == g]); R[g] = (e, ni)
    print(f"{g}: (i) {e}/{ni} = {e/max(ni,1):.1%}  (ii) {e}/{nii} = {e/nii:.1%}")
print("\n## 時期ごと")
Rt = {}
for g in ("O1", "O0"):
    for t, f in (("〜2019", old), ("2020〜", lambda r: not old(r))):
        ids = [i for i in arm if arm[i]["group"] == g and f(arm[i])]
        e, ni, nii = rate(ids); Rt[(g, t)] = (e, ni); print(f"{g} {t}: {e}/{ni}(全 {nii})")
print("\n## 2群(効果線 対 描き文字・動きの線)の balanced accuracy。その他・分からないは外す")
T = [i for i in arm if ans[i]["value"] in ("effect", "kakimoji_motion")]
print("外した:", dict(collections.Counter(ans[i]["label"] for i in arm if i not in T)), "残り", len(T), "効果線", sum(E(i) for i in T))
arms = {"O1": lambda r: r["O1"] == "1", "P1": lambda r: r["P1"] == "1", "N0(全部 描き文字)": lambda r: False}
for k, f in arms.items():
    for t, sel in (("全", lambda r: True), ("〜2019", old), ("2020〜", lambda r: not old(r))):
        S = [i for i in T if sel(arm[i])]; p = [i for i in S if E(i)]; n = [i for i in S if not E(i)]
        tp = sum(f(arm[i]) for i in p) / len(p) if p else float("nan"); tn = sum(not f(arm[i]) for i in n) / len(n) if n else float("nan")
        print(f"  {k:18s} {t:6s} 効果線を当てた {sum(f(arm[i]) for i in p)}/{len(p)}  描き文字を外した {sum(not f(arm[i]) for i in n)}/{len(n)}  balanced {(tp+tn)/2:.3f}")
print("\n## 作品ごと(O1: 効果線/行, O0: 効果線/行)")
w = collections.defaultdict(lambda: {"O1": [0, 0], "O0": [0, 0]})
for i, r in arm.items(): w[r["work"]][r["group"]][1] += 1; w[r["work"]][r["group"]][0] += E(i)
for k in sorted(w): print(" ", k, "O1 %d/%d" % tuple(w[k]["O1"]), "O0 %d/%d" % tuple(w[k]["O0"]))
nc1 = sum(arm[i]["group"] == "O1" and ans[i]["value"] == "other" for i in arm); nc2 = R["O0"][0]
both = [k for k in w if w[k]["O1"][1] and w[k]["O0"][1]]
def split_ok(k):
    o1 = [i for i in arm if arm[i]["work"] == k and arm[i]["group"] == "O1"]; o0 = [i for i in arm if arm[i]["work"] == k and arm[i]["group"] == "O0"]
    return all(E(i) for i in o1) and all(ans[i]["value"] == "kakimoji_motion" for i in o0)
ns = sum(split_ok(k) for k in both)
print(f"\n## NC1: O1 で「その他」{nc1}(予想 ≤ 3)  NC2: O0 で効果線 {nc2}(予想 ≤ 3)")
print(f"## NC3: 両群を持つ作品 {len(both)} のうち、O1 が効果線・O0 が描き文字に分かれた作品 {ns}(予想 ≥ 半分、作品 ≥ 3 で読む)" + ("" if len(both) >= 3 else " → 判定保留"))
for k in both: print("  ", k, "分かれた" if split_ok(k) else "分かれない", {g: [ans[i]["label"] for i in arm if arm[i]["work"] == k and arm[i]["group"] == g] for g in ("O1", "O0")})
ea, na = R["O1"]; eb, nb = R["O0"]; pa, pb = ea / max(na, 1), eb / max(nb, 1)
if na < 12: v = "判定保留(O1 の分母 < 12)"
elif pa >= .80 and pb <= .20: v = "C1 通過"
elif pa <= .60 or pb >= .40: v = "C1 外れ(O1 は 49行の外へ広がらない)"
else: v = "判定保留(間)"
print(f"## C1: O1 {pa:.1%}(分母 {na})/ O0 {pb:.1%}(分母 {nb}) → {v}")
eo, no = Rt[("O1", "〜2019")]
v2 = "判定保留(〜2019 の O1 の分母 < 6)" if no < 6 else ("C1b 通過" if eo / no >= .75 else "C1b 外れ")
print(f"## C1b: 〜2019 の O1 {eo}/{no} → {v2}")
