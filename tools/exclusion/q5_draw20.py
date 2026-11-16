"""Q5: ANB × AC の4セルから各5行を引く(登録 doc/q5_3d_background_trial20_registration_20261116.md、追補1)。

母集団 = census 一覧の .clip 978層(追補1)。AC は data/q5/ac_q5_978.csv(tools/exclusion/q5_ac_run.py)。
ANB = 層の名前が ASCII だけ かつ 祖先の名前のどれかに BG(大文字小文字を区別しない)。
引き方: セルごとに種 20261117 で混ぜ、まだ使っていない作品単位(split_unit)の行を先に取り、足りなければ使った単位から。
セルが5行に満たなければ全部取って数を印字する(埋めない)。作者の答えはまだ無い。
出力: data/q5/q5_trial20.csv(画面の順も種 20261117 で混ぜる)
"""
import csv, hashlib, random
from collections import Counter
from pathlib import Path

IN, OUT = Path("inbox"), Path("data/q5")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
assert sha(IN / "q5_population_20261116.csv") == "8c384bc7a0830bdb"
print(f"sha256 一覧 8c384bc7a0830bdb / 鍵 {sha(IN/'q5_layer_images_key_20261116.csv')} / AC {sha(OUT/'ac_q5_978.csv')}")

pop = [r for r in csv.DictReader(open(IN / "q5_population_20261116.csv")) if r["format"] == "clip"]
key = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(IN / "q5_layer_images_key_20261116.csv"))}
tab = {r["pos"]: r for r in csv.DictReader(open(IN / "q5_layer_images_table_20261116.csv"))}
ac = {r["id"]: r for r in csv.DictReader(open(OUT / "ac_q5_978.csv"))}
assert len(pop) == 978 and len(key) == 978 and len(ac) == 978, (len(pop), len(key), len(ac))

rows = []
for r in pop:
    k = key[(r["page_path"], r["layer_id"])]; a = ac[k["pos"]]
    an = all(ord(c) < 128 for c in r["layer_name"]); ab = "bg" in r["ancestors"].lower()
    rows.append(dict(pos=k["pos"], img=k["image_layer"], page_path=r["page_path"], layer_id=r["layer_id"],
                     layer_name=r["layer_name"], ancestors=r["ancestors"], unit=r["split_unit"], year=r["year_label"],
                     AN=int(an), AB=int(ab), ANB=int(an and ab), AC=int(a["AC"]), cropped=int(a["cropped"]),
                     p3D=float(a["p0"]), top=int(a["top"]), px=int(tab[k["pos"]]["layer_px_alpha_gt0"])))

print("\n## IC2 中身が無く切り詰められない層:", sum(1 for x in rows if not x["cropped"]),
      " うち AC=3D:", sum(x["AC"] for x in rows if not x["cropped"]), "(0 であること)")
for x in rows:
    if not x["cropped"]: print(f"  pos {x['pos']} 画素 {x['px']} AC {x['AC']} 最大の文 {x['top']}")

CELLS = [("両方3D", 1, 1), ("ANBだけ", 1, 0), ("ACだけ", 0, 1), ("両方3Dでない", 0, 0)]
print("\n## セルごとの母集団(引く前)")
for c, b, a in CELLS:
    s = [x for x in rows if x["ANB"] == b and x["AC"] == a]
    print(f"  {c}: {len(s)}  札 {dict(sorted(Counter(x['year'] for x in s).items()))}")
print(f"  報告: AN {sum(x['AN'] for x in rows)} / AB {sum(x['AB'] for x in rows)} / ANB {sum(x['ANB'] for x in rows)} / AC {sum(x['AC'] for x in rows)}")
print("  AC の最大の文:", dict(sorted(Counter(x["top"] for x in rows).items())), "(0 陽性 / 1 手描き / 2 写真 / 3 画面 / 4 文書)")

rng = random.Random(20261117); used = set(); pick = []
for c, b, a in CELLS:
    s = [x for x in rows if x["ANB"] == b and x["AC"] == a]
    rng.shuffle(s)
    got = [x for x in s if x["unit"] not in used]
    first = []
    for x in got:
        if len(first) == 5: break
        if x["unit"] not in {y["unit"] for y in first}: first.append(x)
    rest = [x for x in s if x not in first][: 5 - len(first)]
    sel = first + rest
    for x in sel: x["cell"] = c; used.add(x["unit"])
    print(f"  {c}: 引いた {len(sel)}(新しい作品単位 {len(first)} / 重なり {len(rest)})")
    pick += sel

order = list(range(len(pick))); random.Random(20261117).shuffle(order)
cols = ["q", "cell", "pos", "img", "page_path", "layer_id", "layer_name", "ancestors", "unit", "year", "AN", "AB", "ANB", "AC", "p3D", "top", "px"]
with open(OUT / "q5_trial20.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for qi, i in enumerate(order, 1): w.writerow({**pick[i], "q": f"q5t20_{qi:02d}"})
print(f"\n書いた: {OUT/'q5_trial20.csv'} {len(pick)}行 sha256 {sha(OUT/'q5_trial20.csv')}")
print("作品単位:", len({x['unit'] for x in pick}), " 札:", dict(sorted(Counter(x["year"] for x in pick).items())))
