"""Q43 結果(登録 + 追補1〜2)。A(P1 1)・B(P1 0)で作者が効果線と答えた割合、分母2つ、時期・作品、NC1・NC2、C1。
印字 data/q43/q43_result_print_20261211.txt"""
import json, collections
arm = {r["id"]: r for r in json.load(open("data/frames/q43_hearing/arm_log.json"))}
ans = {}
for l in open("data/frames/q43_hearing/q43_effect_panel_edge_touch_20261211_answers.jsonl"):
    a = json.loads(l); ans[a["item_id"]] = a  # 最新の答え
assert set(ans) == set(arm), "答えと表の id が違う"
era = lambda y: "2020〜" if y[:4] >= "2020" else "〜2019"
unk = lambda a: a["value"] in ("unknown", "none") or a["value"] is None
print("## 答えの内訳(群 × 答え)")
for g in "AB":
    print(g, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["group"] == g)))
print("\n## 一言のある行")
for i in sorted(arm):
    if ans[i]["comment"]: print(" ", i, arm[i]["q"], arm[i]["group"], arm[i]["year"], ans[i]["label"], "/", ans[i]["comment"])
def rate(ids):
    k = [i for i in ids if not unk(ans[i])]; e = sum(ans[i]["value"] == "effect" for i in ids)
    return e, len(k), len(ids)
print("\n## 主の値: 効果線と答えた割合 (i) 分からない・どれでもないを除く / (ii) 全行")
R = {}
for g in "AB":
    e, ni, nii = rate([i for i in arm if arm[i]["group"] == g]); R[g] = (e, ni)
    print(f"{g}: (i) {e}/{ni} = {e/max(ni,1):.1%}  (ii) {e}/{nii} = {e/nii:.1%}")
print("\n## 時期ごと")
for g in "AB":
    for t in ("〜2019", "2020〜"):
        ids = [i for i in arm if arm[i]["group"] == g and era(arm[i]["year"]) == t]
        if ids: e, ni, nii = rate(ids); print(f"{g} {t}: {e}/{ni}(全 {nii})")
print("\n## 作品ごと(作品: A 効果線/行, B 効果線/行)")
w = collections.defaultdict(lambda: {"A": [0, 0], "B": [0, 0]})
for i, r in arm.items():
    w[r["work"]][r["group"]][1] += 1; w[r["work"]][r["group"]][0] += ans[i]["value"] == "effect"
for k in sorted(w): print(" ", k, "A %d/%d" % tuple(w[k]["A"]), "B %d/%d" % tuple(w[k]["B"]))
nc1 = sum(arm[i]["group"] == "A" and ans[i]["value"] == "other" for i in arm)
nc2 = R["B"][0]
print(f"\n## NC1: A で「その他」{nc1}(予想 ≤ 3)  NC2: B で効果線 {nc2}(予想 ≤ 3)")
ea, na = R["A"]; eb, nb = R["B"]; pa, pb = ea / max(na, 1), eb / max(nb, 1)
if na < 12: v = "判定保留(A の分母 < 12)"
elif pa >= .80 and pb <= .20: v = "C1 通過"
elif pa <= .60 or pb >= .40: v = "C1 外れ(P1 は Q42 の作品の外へ広がらない)"
else: v = "判定保留(間)"
print(f"## C1: A {pa:.1%}(分母 {na})/ B {pb:.1%}(分母 {nb}) → {v}")
