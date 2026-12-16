"""Q48 結果(登録 doc/q48_cpg_effect_like_layers_by_stats_registration_20261215.md + 追補1)。H で効果線を含む行(主)、L の同じ数(帰無値)、内訳、名前の群・年ごと、NC、読み。
答えは問いごとに最新の行(選び直しの前の行は数えない、数は印字)。印字 data/cpg/q48_result_print_20261216.txt"""
import json, collections
H = "data/frames/q48_hearing/"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}; n_lines = 0
for l in open(H + "q48_cpg_effect_like_layers_20261216_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == "q48_cpg_effect_like_layers_20261216": ans[a["item_id"]] = a; n_lines += 1
assert set(ans) == set(arm), (len(ans), len(arm))
print(f"答えの行 {n_lines} / 問い {len(ans)}(選び直し {n_lines - len(ans)}、最新を数える)")
unk = lambda i: ans[i]["value"] == "__unknown__"
EF = lambda i: ans[i]["value"] == "effect" or (ans[i]["value"] == "__none__" and "効果線" in (ans[i]["comment"] or ""))
print("## 答えの内訳(層 × 答え)")
for s in "HL": print(s, dict(collections.Counter(ans[i]["label"] for i in arm if arm[i]["stratum"] == s)))
print("\n## 全行(層・名前の群・年・向きのそろい・fill・成分・白一色 → 答え / 一言)")
for i in sorted(arm, key=lambda i: (arm[i]["stratum"], i)):
    r = arm[i]
    print(" ", i, r["src"], r["stratum"], r["name_group"], r["year"], r["orient_coherence"], r["fill"], r["n_comp_ge400"], "白一色" if r["all_white"] else "", "→", ans[i]["label"], "/", ans[i]["comment"])
print("\n## 主の値: 効果線を含む行(効果線 + どれでもないで一言に効果線)")
res = {}
for S in "HL":
    ids = [i for i in arm if arm[i]["stratum"] == S]; ef = sum(EF(i) for i in ids); ni = sum(not unk(i) for i in ids); res[S] = (ef, ni)
    print(f"{S}: (i) {ef}/{ni}  (ii) {ef}/{len(ids)}")
(eh, nh), (el, nl) = res["H"], res["L"]
if nh < 10: v = "判定保留(H の (i) の分母 < 10)"
elif eh >= 8: v = ".cpg にも効果線の層があり、向きのそろいで見つかる。次は線の登録"
elif eh >= 2: v = "効果線の層はあるが、向きのそろいは他のものも拾う。判定保留、誤りの種類を返す"
elif el <= 1: v = "この量では .cpg に効果線の層は見つからない。仮説「層として分けていなかった」と矛盾しない(証明ではない)"
else: v = "効果線の層はあるが、向きのそろいでは見つからない"
print("## 読み:", v)
print("\n## 名前の群・年ごと(効果線を含む / 行)")
for S in "HL":
    for k in ("name_group", "year"):
        print(" ", S, k, {g: "%d/%d" % (sum(EF(i) for i in arm if arm[i]["stratum"] == S and arm[i][k] == g), sum(1 for i in arm if arm[i]["stratum"] == S and arm[i][k] == g)) for g in sorted({arm[i][k] for i in arm if arm[i]["stratum"] == S})})
kk = sum(ans[i]["value"] == "kuro_keshi" for i in arm if arm[i]["stratum"] == "H"); pic = sum(ans[i]["value"] == "picture" for i in arm if arm[i]["stratum"] == "H")
print(f"\n## NC1: H で黒消し {kk}(予想 ≤ 5){' 外れ' if kk > 5 else ''} / NC2: H で絵 {pic}(予想 ≤ 7){' 外れ' if pic > 7 else ''}")
