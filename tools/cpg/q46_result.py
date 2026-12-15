"""Q46 結果(登録 doc/q46_cpg_kakimoji_layers_content_registration_20261215.md + 追補1)。層 A・B・C ごとに「描き文字・動きの線」の割合(分母2つ)、効果線を含む行、年ごと、NC、読み。
印字 data/cpg/q46_result_print_20261215.txt"""
import json, collections
H = "data/frames/q46_hearing/"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}
for l in open(H + "q46_cpg_kakimoji_layers_20261215_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == "q46_cpg_kakimoji_layers_20261215": ans[a["item_id"]] = a
assert set(ans) == set(arm), (len(ans), len(arm))
unk = lambda i: ans[i]["value"] == "__unknown__"
K = lambda i: ans[i]["value"] == "kakimoji_motion"
EF = lambda i: ans[i]["value"] == "effect" or (ans[i]["value"] == "__none__" and "効果線" in (ans[i]["comment"] or ""))
fmt = lambda e, ni, nii: f"(i) {e}/{ni}" + (f" = {e/ni:.0%}" if ni else "") + f"  (ii) {e}/{nii}" + (f" = {e/nii:.0%}" if nii else "")
def rate(ids): ids = list(ids); return sum(K(i) for i in ids), sum(not unk(i) for i in ids), len(ids)
print("## 答えの内訳(層 × 答え)")
for s in "ABC": print(s, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["stratum"] == s)))
print("\n## 描き文字・動きの線でない・一言・分からないの行")
for i in sorted(arm):
    r = arm[i]
    if not K(i) or ans[i]["comment"] or unk(i):
        print(" ", i, r["src"], r["stratum"], repr(r["name"]), r["year"], r["work"], "画素", r["n_px_canvas"], "→", ans[i]["label"], "/", ans[i]["comment"])
print("\n## 主の値(層ごと)と効果線を含む行")
V = {}
for s in "ABC":
    ids = [i for i in arm if arm[i]["stratum"] == s]; e, ni, nii = rate(ids); ef = sum(EF(i) for i in ids); pic = sum(ans[i]["value"] == "picture" for i in ids)
    p = e / ni if ni else 0
    if ni < 8: v = "判定保留(分母 < 8)"
    elif p >= .90: v = "規則を裁定の候補としてユーザーに上げる"
    elif p <= .60: v = "規則は使えない(誤りの種類を返す)"
    else: v = "判定保留(間)"
    V[s] = v
    print(f"{s}: {fmt(e, ni, nii)} / 効果線を含む {ef} / 絵 {pic} → {v}" + (" / 効果線 ≥ 2 → .cpg の効果線はこの層に入っている" if ef >= 2 else ""))
print("足した値(読みに使わない):", fmt(*rate(arm)))
print("\n## 年ごと")
for s in "ABC":
    print(" ", s, {y: "%d/%d" % rate(i for i in arm if arm[i]["stratum"] == s and arm[i]["year"] == y)[::2] for y in sorted({arm[i]["year"] for i in arm if arm[i]["stratum"] == s})})
nc2 = sum(ans[i]["value"] == "picture" for i in arm if arm[i]["stratum"] in "AB")
print(f"\n## NC1: 一言に「頁に無い」{sum('無い' in (ans[i]['comment'] or '') for i in arm)}(予想 ≤ 1) / NC2: A・B で「絵」{nc2}(予想 ≤ 1)、C で「絵」{sum(ans[i]['value'] == 'picture' for i in arm if arm[i]['stratum'] == 'C')}(読みの材料)")
print("白一色の行(r30):", ans["q46_r30"]["label"], "/", ans["q46_r30"]["comment"])
