"""Q5: 作者の20行の答えを読む(登録 doc/q5_3d_background_trial20_registration_20261116.md、追補1〜4)。

正解 = 「はい」。「どれでもない」「分からない」の行は外して数を印字(本体)。ポートフォリオ(作品単位 2018\\PF)の行は外す(追補4)。
主: AC の誤り − ANB の誤り(C1: AC < ANB)。報告: AN / AB / AV。セルごとの「はい」、札(〜2019 / 2020〜)ごと。
報告だけ: 「どれでもない = いいえ」と読んだ値、ポートフォリオを外す前の値。
"""
import csv, hashlib, json, random
from collections import Counter

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
ANS, TR, AV, BK = "data/q5/hearing/answers.jsonl", "data/q5/q5_trial20.csv", "data/q5/av_answers.csv", "data/q5/blind_key.csv"
assert sha(ANS) == "0a8f12fa6713c2fa" and sha(TR) == "27cb70e4bd8ecf74" and sha(AV) == "d0aff3dc831d5035"
print(f"sha256 答え {sha(ANS)} / 20行 {sha(TR)} / AV {sha(AV)}")

last = {}
for l in open(ANS):
    d = json.loads(l); last[d["item_id"]] = d
bk = {r["blind"]: r["q"] for r in csv.DictReader(open(BK))}
av = {bk[r["blind"]]: int(r["answer"] == "はい") for r in csv.DictReader(open(AV))}
rows = []
for r in csv.DictReader(open(TR)):
    a = last[r["q"]]
    rows.append(dict(q=r["q"], cell=r["cell"], year=r["year"], unit=r["unit"].split("\\")[-2:], ans=a["value"], com=a.get("comment", ""),
                     era="〜2019" if r["year"][:4] <= "2019" else "2020〜", PF=r["unit"].endswith("\\2018\\PF"),
                     **{k: int(r[k]) for k in ("AN", "AB", "ANB", "AC")}, AV=av[r["q"]], p3D=float(r["p3D"])))
ARMS = ["ANB", "AN", "AB", "AC", "AV"]
CELLS = ["両方3D", "ANBだけ", "ACだけ", "両方3Dでない"]

def errs(rs, a, y=lambda x: x["ans"] == "yes"):
    fn = sum(y(x) and not x[a] for x in rs); fp = sum(x[a] and not y(x) for x in rs); return fn + fp, fn, fp

def report(rs, title, y=lambda x: x["ans"] == "yes"):
    print(f"\n## {title}: 行 {len(rs)}(はい {sum(map(y, rs))} / いいえ {len(rs) - sum(map(y, rs))})")
    for a in ARMS:
        e, fn, fp = errs(rs, a, y); print(f"  {a}: 誤り {e}(取りこぼし {fn} / 誤検出 {fp})")
    eac, eb = errs(rs, "AC", y)[0], errs(rs, "ANB", y)[0]
    v = "満たす" if eac < eb else ("判定保留(等しい)" if eac == eb else "満たさない(超える)")
    print(f"  C1: AC {eac} − ANB {eb} = {eac - eb} → {v}")
    print("  セルごと(はい / 行):", {c: f"{sum(y(x) for x in rs if x['cell']==c)}/{sum(x['cell']==c for x in rs)}" for c in CELLS})
    for era in ("〜2019", "2020〜"):
        r2 = [x for x in rs if x["era"] == era]
        print(f"  札 {era}: 行 {len(r2)} はい {sum(map(y, r2))} | " + " ".join(f"{a} {errs(r2, a, y)[0]}" for a in ARMS))
    return v

none = [x for x in rows if x["ans"] not in ("yes", "no")]
pf = [x for x in rows if x["PF"] and x["ans"] in ("yes", "no")]
main = [x for x in rows if x["ans"] in ("yes", "no") and not x["PF"]]
print(f"\n## 選別: 20 → どれでもない・分からない {len(none)} を外す → {20 - len(none)} → ポートフォリオ {len(pf)} を外す(追補4)→ **{len(main)}**")
for x in none: print(f"  外した {x['q']} {x['cell']} 答え {x['ans']} 一言 {x['com']!r} | ANB {x['ANB']} AC {x['AC']} AV {x['AV']}")
for x in pf: print(f"  外した(PF) {x['q']} {x['cell']} 答え {x['ans']} 一言 {x['com']!r} | ANB {x['ANB']} AC {x['AC']} AV {x['AV']}")

v = report(main, "主(本体の読み、追補4 の後)")
report([x for x in rows if x["ans"] in ("yes", "no")], "報告: ポートフォリオを外す前")
report([x for x in rows if not x["PF"]], "報告: 「どれでもない」= いいえ と読んだ(ポートフォリオは外す)")

print("\n## NC1 正解の混ぜ替え(種 20261117、主の行)")
ys = [x["ans"] == "yes" for x in main]; random.Random(20261117).shuffle(ys)
print("  AC:", sum(x["AC"] != y for x, y in zip(main, ys)), " ANB:", sum(x["ANB"] != y for x, y in zip(main, ys)))
print("\n## NC2 ACだけ のセルで作者が「いいえ」・どれでもない の行")
for x in rows:
    if x["cell"] == "ACだけ" and x["ans"] != "yes": print(f"  {x['q']} {x['year']} 答え {x['ans']} 一言 {x['com']!r} p3D {x['p3D']:.2f}")
print("\n## 行ごと")
for x in sorted(rows, key=lambda x: (CELLS.index(x["cell"]), x["q"])):
    print(f"  {x['q']} {x['cell']} {x['year']} {'/'.join(x['unit'])} 答え {x['ans']} 一言 {x['com'][:24]!r} | AN {x['AN']} AB {x['AB']} ANB {x['ANB']} AC {x['AC']}(p3D {x['p3D']:.2f}) AV {x['AV']}")
print(f"\n判定(C1、主): {v}")
