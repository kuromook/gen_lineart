"""Q1 黒消し: 作者の17行で C2・C3 を読む(登録 + 追補1〜4)。

主の値 = 作者の判定に対する A3(v1) と A2 の誤りの数の差。「分からない」「どれでもない」と
「絵が違う」の一言の行は外して数を印字。pos 1・10(非表示の断りつき、追補3)は別に印字。
A3b(長方形 ≥ 1、追補4)は報告用。セルは A3(v1) で引いたので、この抽出の上での参考。
"""
import csv, json, hashlib, sys
from collections import defaultdict
from pathlib import Path

D = Path("data/q1")
MIN_AREA, RECT, BLACK, ANG = 400, 0.95, 0.90, 2.0
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
for f in ["hearing/answers.jsonl", "hearing_q1_trial17_key_20261112.csv", "grey_stats_bin1_layers_result_20261112.csv", "grey_stats_bin1_components_20261112.csv"]:
    print(f"sha256 {f} {sha(D/f)}")

res = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(D/"grey_stats_bin1_layers_result_20261112.csv"))}
comps = defaultdict(list)
for r in csv.DictReader(open(D/"grey_stats_bin1_components_20261112.csv")):
    comps[(r["page_path"], r["layer_id"])].append(r)
def off(a): a = float(a) % 90; return min(a, 90 - a)
def feats(k):
    nd = int(res[k]["n_drawn"]); pb = int(res[k]["n_pure_black"]) / nd if nd else 0
    big = [c for c in comps[k] if int(c["area"]) >= MIN_AREA]
    rects = [c for c in big if int(c["area"]) / float(c["minrect_area"]) >= RECT]
    return pb, len(rects), sum(off(c["minrect_angle_deg"]) > ANG for c in rects)
key = {int(r["pos"]): r for r in csv.DictReader(open(D/"hearing_q1_trial17_key_20261112.csv"))}
ans = {}
for line in open(D/"hearing/answers.jsonl"):
    a = json.loads(line); ans[a["item_id"]] = a  # 最新の行
rows, dropped = [], []
for pos, k in sorted(key.items()):
    a = ans[f"q1t17_{pos:02d}"]
    pb, nr, rr = feats((k["page_path"], k["layer_id"]))
    A3b = nr >= 1 and pb >= BLACK and rr >= 1
    r = dict(pos=pos, cell=k["cell"], group=k["group"], unit=k["split_unit"].split("\\")[-1], A2=k["A2"] == "1", A2m=k["group"] in ("S", "M"), A3=k["A3"] == "1",
             A4=k["A4"] == "1", A3b=A3b, nrect=nr, rrot=rr, pb=pb, ans=a["value"], comment=a.get("comment", ""), hidden_note=pos in (1, 10))
    (rows if a["value"] in ("yes", "no") else dropped).append(r)

print("\n## 行ごと(セル / 系 / 作者 / A2 A3 A4 A3b / 長方形成分・うち回転 / 純黒 / 一言)")
for r in rows + dropped:
    print(f"pos{r['pos']:>2} {r['cell']:<5} {r['group']} 作者={r['ans']:<4} A2={int(r['A2'])} A3={int(r['A3'])} A4={int(r['A4'])} A3b={int(r['A3b'])} "
          f"rect={r['nrect']}/{r['rrot']} pb={r['pb']:.3f}{' [非表示の断り]' if r['hidden_note'] else ''} {r['comment']}")
print(f"\n外した行(分からない・どれでもない): {len(dropped)}")
pos_comment = [r['pos'] for r in rows if r['comment']]
print(f"一言のある行: {pos_comment}(「絵が違う」の旨なら外す —— 下で目で確かめる)")

def err(arm, rs): return sum((r[arm]) != (r["ans"] == "yes") for r in rs)
def table(rs, title):
    print(f"\n## {title}(n={len(rs)}、作者「はい」{sum(r['ans']=='yes' for r in rs)})")
    for arm in ("A2", "A2m", "A3", "A4", "A3b"):
        fp = sum(r[arm] and r["ans"] == "no" for r in rs); fn = sum((not r[arm]) and r["ans"] == "yes" for r in rs)
        print(f"  {arm}: 誤り {fp+fn}(偽陽性 {fp} / 偽陰性 {fn})")
    print(f"  A3 が正しく A2 が誤る行: {[r['pos'] for r in rs if (r['A3'] == (r['ans']=='yes')) and (r['A2'] != (r['ans']=='yes'))]}")
    print(f"  A2 が正しく A3 が誤る行: {[r['pos'] for r in rs if (r['A2'] == (r['ans']=='yes')) and (r['A3'] != (r['ans']=='yes'))]}")
    return err("A3", rs), err("A2", rs), err("A4", rs), [r['pos'] for r in rs if (r['A3'] == (r['ans']=='yes')) and (r['A2'] != (r['ans']=='yes'))]
e3, e2, e4, win = table(rows, "全17行のうち答えのある行")
table([r for r in rows if not r["hidden_note"]], "非表示の断りの2行(pos 1・10)を外した行")
print("\n## セルごと")
for c in ("両方陽性", "A2だけ", "A3だけ", "両方陰性"):
    rs = [r for r in rows if r["cell"] == c]; print(f"  {c}: n={len(rs)} 作者はい {sum(r['ans']=='yes' for r in rs)} / いいえ {sum(r['ans']=='no' for r in rs)}")
print("\n## 判定(登録の条件)")
c2 = "満たす(統計量は名前に何かを足す)" if (e3 < e2 and win) else ("判定保留(差が出ない)" if e3 == e2 else "満たさない")
print(f"  C2: A3 誤り {e3} vs A2 誤り {e2} → {c2}")
print(f"  C3: A3 誤り {e3} vs A4 誤り {e4} → {'満たす' if e3 < e4 else '満たさない(形の列は純黒の割合に何も足していない)'}")
