"""Q7: ANB × AC の4セルから各5行を引く(登録 doc/q7_3d_background_name_rule_trial20_registration_20261117.md)。

母集団 = Q5 の .clip 978層 − Q5 の20行 − 作品単位 2018\\PF。AC は data/q5/ac_q5_978.csv をそのまま(計算し直さない)。
引き方: セルごとに種 20261118 で混ぜ、Q5 の20行とこの便でまだ使っていない作品単位を先に、足りなければ使った単位から。
出力: data/q7/q7_trial20.csv(q の順も種 20261118 で混ぜる)。作者の答えはまだ無い。
"""
import csv, hashlib, random
from collections import Counter
from pathlib import Path

IN, OUT = Path("inbox"), Path("data/q7"); OUT.mkdir(parents=True, exist_ok=True)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
assert sha(IN / "q5_population_20261116.csv") == "8c384bc7a0830bdb" and sha("data/q5/q5_trial20.csv") == "27cb70e4bd8ecf74"
print(f"sha256 一覧 8c384bc7a0830bdb / Q5 の20行 27cb70e4bd8ecf74 / AC {sha('data/q5/ac_q5_978.csv')}")

pop = [r for r in csv.DictReader(open(IN / "q5_population_20261116.csv")) if r["format"] == "clip"]
key = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(IN / "q5_layer_images_key_20261116.csv"))}
ac = {r["id"]: r for r in csv.DictReader(open("data/q5/ac_q5_978.csv"))}
q5 = list(csv.DictReader(open("data/q5/q5_trial20.csv")))
q5pos = {r["pos"] for r in q5}; q5units = {r["unit"] for r in q5}

rows, drop = [], Counter()
for r in pop:
    k = key[(r["page_path"], r["layer_id"])]
    if k["pos"] in q5pos: drop["Q5 の20行"] += 1; continue
    if r["split_unit"].endswith("\\2018\\PF"): drop["ポートフォリオ 2018\\PF"] += 1; continue
    a = ac[k["pos"]]; an = all(ord(c) < 128 for c in r["layer_name"]); ab = "bg" in r["ancestors"].lower()
    rows.append(dict(pos=k["pos"], img=k["image_layer"], page_path=r["page_path"], layer_id=r["layer_id"], layer_name=r["layer_name"],
                     ancestors=r["ancestors"], unit=r["split_unit"], year=r["year_label"], AN=int(an), AB=int(ab),
                     ANB=int(an and ab), AC=int(a["AC"]), p3D=float(a["p0"]), top=int(a["top"])))
print(f"\n## 選別: 978 → {dict(drop)} → {len(rows)}")

CELLS = [("両方3D", 1, 1), ("ANBだけ", 1, 0), ("ACだけ", 0, 1), ("両方3Dでない", 0, 0)]
print("## セルごとの母集団(引く前)")
for c, b, a in CELLS:
    s = [x for x in rows if x["ANB"] == b and x["AC"] == a]
    print(f"  {c}: {len(s)}  札 {dict(sorted(Counter(x['year'] for x in s).items()))}")

rng = random.Random(20261118); used = set(q5units); pick = []
for c, b, a in CELLS:
    s = [x for x in rows if x["ANB"] == b and x["AC"] == a]; rng.shuffle(s)
    first = []
    for x in s:
        if len(first) == 5: break
        if x["unit"] not in used and x["unit"] not in {y["unit"] for y in first}: first.append(x)
    rest = [x for x in s if x not in first][: 5 - len(first)]
    for x in first + rest: x["cell"] = c; used.add(x["unit"])
    print(f"  {c}: 引いた {len(first) + len(rest)}(新しい作品単位 {len(first)} / 重なり {len(rest)})")
    pick += first + rest

order = list(range(len(pick))); random.Random(20261118).shuffle(order)
cols = ["q", "cell", "pos", "img", "page_path", "layer_id", "layer_name", "ancestors", "unit", "year", "AN", "AB", "ANB", "AC", "p3D", "top"]
with open(OUT / "q7_trial20.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for qi, i in enumerate(order, 1): w.writerow({**pick[i], "q": f"q7t20_{qi:02d}"})
print(f"\n書いた: {OUT/'q7_trial20.csv'} {len(pick)}行 sha256 {sha(OUT/'q7_trial20.csv')}")
print("作品単位:", len({x['unit'] for x in pick}), " 札:", dict(sorted(Counter(x["year"] for x in pick).items())))
