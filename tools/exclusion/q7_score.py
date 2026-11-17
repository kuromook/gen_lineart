"""Q7: 作者の20行の答えを読む(登録 doc/q7_3d_background_name_rule_trial20_registration_20261117.md、追補1・2)。

正解 = 「3D背景」(yes)。「どれでもない」「分からない」は外して数を印字(本体)。報告だけ: 「どれでもない = 3Dでない」。
C1: 答えの残った行で ANB の一致 ≥ 90% かつ ANB の誤り < A0 の誤り。
報告: AN / AB / AC / AV、セルごと、札ごと、セルの母集団の数で重みを付けた ANB の適合率・再現率。
"""
import csv, hashlib, json, math, random
from collections import Counter

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
ANS, TR, AV, BK = "data/q7/hearing/answers.jsonl", "data/q7/q7_trial20.csv", "data/q7/av_answers.csv", "data/q7/blind_key.csv"
assert sha(ANS) == "2d33f29645120942" and sha(TR) == "d4c14748bcf53c35" and sha(AV) == "ccaebc9033dffd14"
print(f"sha256 答え {sha(ANS)} / 20行 {sha(TR)} / AV {sha(AV)}")
CELLPOP = {"両方3D": 106, "ANBだけ": 16, "ACだけ": 26, "両方3Dでない": 778}  # 追補1(引く前の印字)
CELLS = list(CELLPOP)

last = {}
for l in open(ANS):
    d = json.loads(l); last[d["item_id"]] = d
bk = {r["blind"]: r["q"] for r in csv.DictReader(open(BK))}
av = {bk[r["blind"]]: int(r["answer"] == "はい") for r in csv.DictReader(open(AV))}
ac_src = {r["id"]: int(r["AC"]) for r in csv.DictReader(open("data/q5/ac_q5_978.csv"))}
rows = []
for r in csv.DictReader(open(TR)):
    a = last[r["q"]]
    assert int(r["AC"]) == ac_src[r["pos"]]  # IC1: AC は Q5 の値のまま
    rows.append(dict(q=r["q"], cell=r["cell"], year=r["year"], unit="/".join(r["unit"].split("\\")[-2:]), ans=a["value"], com=a.get("comment", ""),
                     era="〜2019" if r["year"][:4] <= "2019" else "2020〜", **{k: int(r[k]) for k in ("AN", "AB", "ANB", "AC")},
                     AV=av[r["q"]], A0=0, A1=1, p3D=float(r["p3D"])))
print("IC1: 20行の AC は data/q5/ac_q5_978.csv と一致")
ARMS = ["ANB", "A0", "A1", "AN", "AB", "AC", "AV"]

def errs(rs, a, y):
    fn = sum(y(x) and not x[a] for x in rs); fp = sum(x[a] and not y(x) for x in rs); return fn + fp, fn, fp

def report(rs, title, y):
    n, ny = len(rs), sum(map(y, rs))
    print(f"\n## {title}: 行 {n}(3D背景 {ny} / 3Dでない {n - ny})")
    for a in ARMS:
        e, fn, fp = errs(rs, a, y); print(f"  {a}: 誤り {e}(取りこぼし {fn} / 誤検出 {fp})  一致 {n - e}/{n}")
    assert errs(rs, "A0", y)[0] == ny and errs(rs, "A1", y)[0] == n - ny  # IC2(恒等式)
    e, e0, need = errs(rs, "ANB", y)[0], errs(rs, "A0", y)[0], math.ceil(0.9 * n)
    ok = (n - e) >= need and e < e0
    print(f"  C1: ANB 一致 {n - e}/{n}(要 {need} 以上)かつ ANB 誤り {e} < A0 誤り {e0} → {'満たす' if ok else '満たさない'}")
    print("  セルごと(3D背景 / 行):", {c: f"{sum(y(x) for x in rs if x['cell']==c)}/{sum(x['cell']==c for x in rs)}" for c in CELLS})
    for era in ("〜2019", "2020〜"):
        r2 = [x for x in rs if x["era"] == era]
        print(f"  札 {era}: 行 {len(r2)} 3D背景 {sum(map(y, r2))} | " + " ".join(f"{a} {errs(r2, a, y)[0]}" for a in ("ANB", "AC", "AV")))
    # 報告: セルの重みで戻した推定(5行ずつなので幅は広い)
    rate = {c: (sum(y(x) for x in rs if x["cell"] == c) / max(1, sum(x["cell"] == c for x in rs))) for c in CELLS}
    tp = sum(CELLPOP[c] * rate[c] for c in ("両方3D", "ANBだけ")); pos = sum(CELLPOP[c] * rate[c] for c in CELLS)
    print(f"  報告(重みで戻す): ANB の適合率 ≈ {tp / (CELLPOP['両方3D'] + CELLPOP['ANBだけ']):.2f} / 再現率 ≈ {tp / pos if pos else float('nan'):.2f}"
          f"(3D背景の推定 {pos:.0f} 層 / 926)")
    return ok

drop = [x for x in rows if x["ans"] not in ("yes", "no")]
main = [x for x in rows if x["ans"] in ("yes", "no")]
print(f"\n## 選別: 20 → どれでもない・分からない {len(drop)} を外す → **{len(main)}**")
for x in drop: print(f"  外した {x['q']} {x['cell']} 答え {x['ans']} 一言 {x['com']!r} | ANB {x['ANB']} AC {x['AC']} AV {x['AV']}")
ok = report(main, "主(本体の読み)", lambda x: x["ans"] == "yes")
report([x for x in rows if x["ans"] != "__unknown__"], "報告: どれでもない = 3Dでない(分からないは外す)", lambda x: x["ans"] == "yes")

print("\n## NC1 正解の混ぜ替え(種 20261118、主の行)")
ys = [x["ans"] == "yes" for x in main]; random.Random(20261118).shuffle(ys)
print("  ANB:", sum(x["ANB"] != y for x, y in zip(main, ys)))
print("\n## NC2 ANBだけ のセルで「3Dでない」・どれでもない の行")
for x in rows:
    if x["cell"] == "ANBだけ" and x["ans"] != "yes": print(f"  {x['q']} {x['year']} {x['unit']} 答え {x['ans']} 一言 {x['com']!r}")
print("\n## 行ごと")
for x in sorted(rows, key=lambda x: (CELLS.index(x["cell"]), x["q"])):
    print(f"  {x['q']} {x['cell']} {x['year']} {x['unit']} 答え {x['ans']} 一言 {x['com'][:20]!r} | AN {x['AN']} AB {x['AB']} ANB {x['ANB']} AC {x['AC']}(p3D {x['p3D']:.2f}) AV {x['AV']}")
print(f"\n判定(C1、主): {'満たす' if ok else '満たさない'}")
