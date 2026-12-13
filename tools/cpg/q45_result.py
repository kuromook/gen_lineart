"""Q45 結果(登録 doc/q45_cpg_kuro_keshi_folder_ks_registration_20261212.md + 追補1〜4)。
主の値: KS′ 1・KS′ 0 で「黒消し」の割合(分母 (i) 分からない等を除く / (ii) 全行)。folder・name、作品、年、祖先の表示(報告)ごと。NC1・NC2、読み。
印字 data/cpg/q45_result_print_20261213.txt"""
import json, collections
H = "data/frames/q45_hearing/"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}
for l in open(H + "q45_cpg_kuro_keshi_20261213_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == "q45_cpg_kuro_keshi_20261213": ans[a["item_id"]] = a  # 選び直しは最後の行
assert set(ans) == set(arm), (len(ans), len(arm))
unk = lambda i: ans[i]["value"] in ("__unknown__", "__none__", None)
K = lambda i: ans[i]["value"] == "kuro_keshi"
def rate(ids):
    ids = list(ids); k = [i for i in ids if not unk(i)]; e = sum(K(i) for i in ids); return e, len(k), len(ids)
fmt = lambda e, ni, nii: f"(i) {e}/{ni}" + (f" = {e/ni:.1%}" if ni else "") + f"  (ii) {e}/{nii}" + (f" = {e/nii:.1%}" if nii else "")
print("## 答えの内訳(側 × 答え)")
for s in ("KS1", "KS0"): print(s, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["side"] == s)))
print("\n## 黒消しでない・一言・分からないの行")
for i in sorted(arm):
    r = arm[i]
    if not K(i) or ans[i]["comment"] or unk(i):
        print(" ", i, r["src"], r["side"], r["group"], r["year"], r["work"], "rshare", r["rshare"], "KR", r["KR"], "祖先非表示" if r["hidden_anc"] else "", "→", ans[i]["label"], "/", ans[i]["comment"])
print("\n## 主の値")
R = {}
for s in ("KS1", "KS0"):
    R[s] = rate(i for i in arm if arm[i]["side"] == s); print(s, fmt(*R[s]))
A = rate(arm); print("全行(F の値。KS′ で寄せて引いたので母集団の割合ではない)", fmt(*A))
for name, f in (("folder・name", lambda r: r["group"]), ("年", lambda r: r["year"]), ("作品", lambda r: r["work"]), ("祖先のフォルダー(報告、棒ではない)", lambda r: "非表示" if r["hidden_anc"] else "表示")):
    print(f"\n## {name} ごと")
    for v in sorted({f(r) for r in arm.values()}):
        print(f"  {v}: " + " / ".join(f"{s} " + fmt(*rate(i for i in arm if arm[i]["side"] == s and f(arm[i]) == v)) for s in ("KS1", "KS0")))
oth1 = sum(arm[i]["side"] == "KS1" and ans[i]["value"] == "other" for i in arm); oth = sum(ans[i]["value"] == "other" for i in arm)
print(f"\n## NC1: KS′ 1 で「その他」{oth1}(予想 ≤ 2)  NC2: 全行で「その他」{oth}(予想 ≤ 2)。NC3 は門で 0")
(e1, n1, _), (e0, n0, _), (ea, na, nall) = R["KS1"], R["KS0"], A
p1, p0, pa = e1 / max(n1, 1), e0 / max(n0, 1), ea / max(na, 1)
if n1 < 12: v = "判定保留(KS′ 1 の (i) の分母 < 12)"
elif ea == nall or (pa >= .90 and p0 >= .80): v = "F で足りる(フォルダー・名前の規則を裁定としてユーザーに上げる。KS′ は要らない)"
elif p1 >= .80 and p0 <= .20: v = "KS′ が分ける(フォルダー・名前 × KS′ 1 → 黒消し をユーザーに上げる)"
elif p1 <= .60: v = "KS′ は .cpg へ移らない(誤りの種類を返す)"
else: v = "判定保留(間)"
print(f"## 読み: 全行 {pa:.1%}(分母 {na}、全 {nall})/ KS′ 1 {p1:.1%}(分母 {n1})/ KS′ 0 {p0:.1%}(分母 {n0}) → {v}")
