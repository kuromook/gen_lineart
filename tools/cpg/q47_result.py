"""Q47 結果(登録 doc/q47_cpg_front_processing_layers_content_registration_20261215.md + 追補1)。A で効果線を含む行(主)、C の同じ数、内訳、年ごと、NC、読み。
印字 data/cpg/q47_result_print_20261215.txt"""
import json, collections
H = "data/frames/q47_hearing/"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}
for l in open(H + "q47_cpg_front_layers_20261215_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == "q47_cpg_front_layers_20261215": ans[a["item_id"]] = a
assert set(ans) == set(arm), (len(ans), len(arm))
unk = lambda i: ans[i]["value"] == "__unknown__"
K = lambda i: ans[i]["value"] == "kakimoji_motion"
EF = lambda i: ans[i]["value"] == "effect" or (ans[i]["value"] == "__none__" and "効果線" in (ans[i]["comment"] or ""))
fmt = lambda e, ni, nii: f"(i) {e}/{ni}" + (f" = {e/ni:.0%}" if ni else "") + f"  (ii) {e}/{nii}" + (f" = {e/nii:.0%}" if nii else "")
def rate(ids): ids = list(ids); return sum(K(i) for i in ids), sum(not unk(i) for i in ids), len(ids)
print("## 答えの内訳(層 × 答え)")
for s in "AC": print(s, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["stratum"] == s)))
print("\n## 描き文字・動きの線でない・一言・分からないの行")
for i in sorted(arm):
    r = arm[i]
    if not K(i) or ans[i]["comment"] or unk(i):
        print(" ", i, r["src"], r["stratum"], repr(r["name"]), r["year"], r["work"], "画素", r["n_px_canvas"], "→", ans[i]["label"], "/", ans[i]["comment"])
print("\n## 主の値: 効果線を含む行(効果線 + どれでもないで一言に効果線)")
for S in "AC":
    ids = [i for i in arm if arm[i]["stratum"] == S]; ef = sum(EF(i) for i in ids); ni = sum(not unk(i) for i in ids)
    print(f"{S}: {ef}/{ni}(全 {len(ids)})")
ids = [i for i in arm if arm[i]["stratum"] == "A"]; ef = sum(EF(i) for i in ids); ni = sum(not unk(i) for i in ids)
if ni < 14: v = "判定保留(A の分母 < 14)"
elif ef >= 14: v = "前面処理の直下の レイヤー* → 効果線 を裁定の候補としてユーザーに上げる"
elif ef >= 4: v = "前面処理に効果線は入っているが名前・フォルダーでは決まらない → 統計量へ(この30行を札に)"
else: v = "前面処理は効果線の置き場ではない → 統計量で .cpg 全体を探す方へ"
print("## 読み:", v)
print("\n## 年ごと(A・C、効果線を含む / 行)")
for S in "AC":
    print(" ", S, {y: "%d/%d" % (sum(EF(i) for i in arm if arm[i]["stratum"] == S and arm[i]["year"] == y), sum(1 for i in arm if arm[i]["stratum"] == S and arm[i]["year"] == y)) for y in sorted({arm[i]["year"] for i in arm if arm[i]["stratum"] == S})})
print(f"\n## NC1: 一言に「頁に無い」{sum('無い' in (ans[i]['comment'] or '') for i in arm)}(予想 ≤ 1) / NC2: C で効果線 {sum(EF(i) for i in arm if arm[i]['stratum'] == 'C')}(予想 ≤ 2)")
print("白一色の行(r30):", arm["q47_r30"]["stratum"], ans["q47_r30"]["label"], "/", ans["q47_r30"]["comment"])
