"""Q49 結果(登録 doc/q49_cpg_front_layer_named_layer_kuro_keshi_registration_20261216.md)。U で黒消しの行(主)、X の同じ数(合わせない)、内訳、年ごと、NC、読み。
答えは問いごとに最新の行。印字 data/cpg/q49_result_print_20261216.txt"""
import json, collections
H = "data/frames/q49_hearing/"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}; n_lines = 0
for l in open(H + "q49_cpg_front_named_layer_20261216_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == "q49_cpg_front_named_layer_20261216": ans[a["item_id"]] = a; n_lines += 1
assert set(ans) == set(arm), (len(ans), len(arm))
print(f"答えの行 {n_lines} / 問い {len(ans)}")
unk = lambda i: ans[i]["value"] == "__unknown__"
KK = lambda i: ans[i]["value"] == "kuro_keshi" or (ans[i]["value"] == "__none__" and "黒消し" in (ans[i]["comment"] or ""))
print("## 答えの内訳(層 × 答え)")
for s in "UX": print(s, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["stratum"] == s)))
print("\n## 黒消しでない・一言・分からないの行")
for i in sorted(arm):
    r = arm[i]
    if not KK(i) or ans[i]["comment"] or unk(i):
        print(" ", i, r["src"], r["stratum"], r["year"], r["work"], "画素", r["n_px_canvas"], "→", ans[i]["label"], "/", ans[i]["comment"])
res = {}
print("\n## 主の値: 黒消しの行(黒消し + どれでもないで一言に黒消し)")
for S in "UX":
    ids = [i for i in arm if arm[i]["stratum"] == S]; k = sum(KK(i) for i in ids); ni = sum(not unk(i) for i in ids); res[S] = (k, ni)
    print(f"{S}: (i) {k}/{ni}" + (f" = {k/ni:.0%}" if ni else "") + f"  (ii) {k}/{len(ids)}")
(ku, nu), (kx, nx) = res["U"], res["X"]
if nu < 16: v = "判定保留(U の (i) の分母 < 16)"
elif ku / nu >= .9 and nx and kx / nx >= .8: v = "「前面処理の直下・名前 レイヤー 完全一致 → 黒消し」を裁定の候補としてユーザーに上げる"
elif ku / nu >= .9: v = "名前とフォルダーは Q47 の幅の中でだけ効く。外れた行の種類を返す"
elif ku / nu >= .5: v = "名前とフォルダーでは決まらない。外れた行の種類を返す"
else: v = "Q47 の 18/18 は標本の偏り。規則にしない"
print("## 読み:", v)
print("\n## 年ごと(黒消し / 行)")
for S in "UX":
    print(" ", S, {y: "%d/%d" % (sum(KK(i) for i in arm if arm[i]["stratum"] == S and arm[i]["year"] == y), sum(1 for i in arm if arm[i]["stratum"] == S and arm[i]["year"] == y)) for y in sorted({arm[i]["year"] for i in arm if arm[i]["stratum"] == S})})
print(f"\n## NC1: 一言に「頁に無い」{sum('無い' in (ans[i]['comment'] or '') for i in arm)}(予想 ≤ 1)")
