"""Q3 黒消し v3: 作者の17行の答えを読む(登録 doc/q3_kuro_keshi_coverage_registration_20261115.md 本体 + 追補4・5)。

主の値 = 時期ごとに、A3c の誤り − 名前の下限の誤り(新は A2、旧は A2m)。
「分からない」「どれでもない」の行は外して数を印字(追補5)。外した行の腕は名前を付けて別に印字し、読まない。
CSP で非表示の行は別に印字する(追補4)。作品単位ごとにも印字する。
"""
import csv, hashlib, json
from collections import Counter

ANS = "data/q3/hearing/answers.jsonl"
KEY = "inbox/q3_trial17_images_key_20261116.csv"
LST = "data/q3/q3_trial17_layers_20261116.csv"

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
assert sha(LST) == "39e8457f6552ef79", sha(LST)
assert sha(ANS) == "f5f33f094b8cbe1b", sha(ANS)
print(f"sha256 一覧 {sha(LST)} / 答え {sha(ANS)} / 鍵 {sha(KEY)}")

lst = list(csv.DictReader(open(LST)))
key = list(csv.DictReader(open(KEY, encoding="utf-8-sig")))
assert len(key) == 17
for r in key:  # 鍵の列が一覧の行と同じか
    s = lst[int(r["src_row"]) - 1]
    assert all(s[c] == r[c] for c in s), r["pos"]
print("鍵と一覧: 17行とも一致")

last = {}
for l in open(ANS):
    d = json.loads(l); last[d["item_id"]] = d
assert len(last) == 17

rows, dropped = [], []
for r in key:
    a = last[f"q3t17_{int(r['pos']):02d}"]
    x = dict(pos=int(r["pos"]), cell=r["cell"], era=r["era"], unit=r["split_unit"].split("\\")[-2:],
             hidden=r["layer_visible_in_csp"] == "0", ans=a["value"], com=a.get("comment", ""),
             **{k: int(r[k]) for k in ("A2", "A2m", "A3c", "A3r", "A4")})
    (rows if x["ans"] in ("yes", "no") else dropped).append(x)

print(f"\n## 外した行(分からない・どれでもない): {len(dropped)}  前 17 → 後 {len(rows)}(追補5)")
for x in dropped:
    print(f"  pos {x['pos']} {x['cell']} {x['era']} 答え {x['ans']} 一言 {x['com']!r} 非表示 {int(x['hidden'])} "
          f"| A2 {x['A2']} A2m {x['A2m']} A3c {x['A3c']} A3r {x['A3r']} A4 {x['A4']}(読まない)")

print("\n## 行ごと")
print("pos\tセル\t時期\t作品単位\t非表示\t答え\tA2\tA2m\tA3c\tA3r\tA4")
for x in sorted(rows, key=lambda x: (x["era"], x["cell"], x["pos"])):
    print(f"{x['pos']}\t{x['cell']}\t{x['era']}\t{'/'.join(x['unit'])}\t{int(x['hidden'])}\t{x['ans']}\t"
          f"{x['A2']}\t{x['A2m']}\t{x['A3c']}\t{x['A3r']}\t{x['A4']}")

def err(rs, a): return sum(x[a] != (x["ans"] == "yes") for x in rs)
print("\n## C2(時期ごと): A3c の誤り < 下限の誤り、かつ A3c が正しく下限が誤る行 ≥ 1")
res = {}
for era, base in (("新", "A2"), ("旧", "A2m")):
    rs = [x for x in rows if x["era"] == era]
    ey = sum(x["ans"] == "yes" for x in rs)
    e3, eb = err(rs, "A3c"), err(rs, base)
    win = sum(x["A3c"] == (x["ans"] == "yes") and x[base] != (x["ans"] == "yes") for x in rs)
    lose = sum(x["A3c"] != (x["ans"] == "yes") and x[base] == (x["ans"] == "yes") for x in rs)
    ok = e3 < eb and win >= 1
    res[era] = "満たす" if ok else ("判定保留(等しい)" if e3 == eb else "満たさない(超える)")
    print(f"  {era}: 行 {len(rs)}(はい {ey} / いいえ {len(rs)-ey})  A3c 誤り {e3} / {base} 誤り {eb}  差 {e3-eb}  "
          f"A3c だけ正しい {win} / {base} だけ正しい {lose}  → {res[era]}")
    print(f"      報告: A3r {err(rs,'A3r')} / A4 {err(rs,'A4')} / A2 {err(rs,'A2')} / A2m {err(rs,'A2m')}  "
          f"C3(A3c < A4): {'はい' if e3 < err(rs,'A4') else 'いいえ'}")
print("  両方陰性のセルは 2行しかない(追補4)" + f"、答えが残ったのは {sum(x['cell']=='両方陰性' for x in rows)}")

print("\n## セルごと(はい / 行)")
for c in ("両方陽性", "A2だけ", "A3cだけ", "両方陰性"):
    rs = [x for x in rows if x["cell"] == c]
    print(f"  {c}: はい {sum(x['ans']=='yes' for x in rs)} / {len(rs)}")
print("\n## CSP で非表示の行(別に印字)")
for x in rows + dropped:
    if x["hidden"]: print(f"  pos {x['pos']} {x['cell']} 答え {x['ans']} 一言 {x['com']!r}")
print("\n## 作品単位ごと(はい / 行)")
for u, n in Counter("/".join(x["unit"]) for x in rows).items():
    rs = [x for x in rows if "/".join(x["unit"]) == u]
    print(f"  {u}: はい {sum(x['ans']=='yes' for x in rs)} / {n}  A3c 誤り {err(rs,'A3c')}")
