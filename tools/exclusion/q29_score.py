"""Q29: 届いた列の点検(IC1b・IC2)・発火(NC4)・作者の20行を引く(登録 doc/q29_..._20261125.md)。
作者の答えは無い。T_n 15・T_s 0.5(Q11 追補4)。
  python q29_score.py check   → IC1b・IC2・発火の印字
  python q29_score.py draw    → 20行(種 20261125)を data/q29/draw20_20261125.csv に
"""
import csv, sys, random, json, collections
import numpy as np, cv2
from collections import Counter, defaultdict

TN, TS = 15, 0.5
key = lambda r: (r["page_path"], r["layer_id"])
sset = lambda r: r["set"].split(":", 1)[1] if ":" in r["set"] else r["set"]
f = lambda x: float(x) if x not in ("", None) else 0.0
D11, D29 = "data/q11/", "data/q29/"


def load():
    lay2 = list(csv.DictReader(open(D11 + "q11_per_panel_layers_v2_20261120.csv")))
    U = {key(r): r for r in lay2 if (not r["reason"]) and r["koma_source"] != "" and r["koma_note"] == ""}
    pan = defaultdict(list)
    for r in csv.DictReader(open(D11 + "q11_per_panel_panels_v2_20261120.csv")):
        if key(r) in U: pan[key(r)].append(r)
    add = {key(r): r for r in csv.DictReader(open(D29 + "add_layers.csv"))}
    A = {}
    for r in csv.DictReader(open(D29 + "q29_r5_per_panel_layers_20261125.csv")):
        k = key(r); assert k in add, k
        r = dict(r); r["set"] = add[k]["set"]; A[k] = r
    assert len(A) == 161 and not (set(A) & set(U))
    for r in csv.DictReader(open(D29 + "q29_r5_per_panel_panels_20261125.csv")):
        if key(r) in A: pan[key(r)].append(r)
    ls = {key(r): r for r in csv.DictReader(open("data/q9/q9_line_stats_20261118.csv"))}
    jn = {key(r): r for r in csv.DictReader(open("data/q9/q9_junction_20261119.csv"))}
    return U, A, pan, ls, jn, add


def three(k, ls, jn):
    a, j = ls.get(k), jn.get(k)
    if a is None or j is None or a["reason"] or j["reason"]: return False
    return f(a["len_p50"]) >= 60 and f(a["seg_len_per_drawn"]) >= 0.4 and f(j["junction_per_len"]) <= 10


def af3(k, pan, ls, jn, noP=False):
    if not three(k, ls, jn): return False
    tot = sum(f(p["len_sum"]) for p in pan[k]); good = 0.0; hit = False
    for p in pan[k]:
        if int(p["n_long"]) < 5: continue
        if f(p["par_frac"]) >= 0.8: ok = True
        elif f(p["conv_frac"]) >= 0.8: ok = noP or int(p["n_lines"]) >= TN
        else: ok = False
        if ok: good += f(p["len_sum"]); hit = True
    return hit and tot > 0 and good / tot >= TS


def an(r): return sset(r).startswith("effect")


def check():
    U, A, pan, ls, jn, add = load()
    print(f"母集団 Q11 {len(U)} + 足す {len(A)} = {len(U) + len(A)}")
    print("\n## IC1b(Q22 の146頁から乱数3頁: 区画の数 = 抽出側の n_panels_page)")
    pages = json.load(open(D29 + "pages.json"))
    q22 = {r["page_path"] for r in csv.DictReader(open("data/frames/q22_pop_20261124.csv"))}
    cand = sorted(p for p in pages if p in q22)
    rnd = random.Random(20261125); ok = 0
    for p in rnd.sample(cand, 3):
        lab = cv2.imread(D29 + f"r5_labels/{pages[p]['key']}.png", cv2.IMREAD_UNCHANGED)
        mine = len(np.unique(lab[lab > 0])); theirs = {A[k]["n_panels_page"] for k in A if k[0] == p}
        good = theirs == {str(mine)}; ok += good
        print(f"  {'/'.join(p.split(chr(92))[-3:])}: Q {mine} / 抽出側 {sorted(theirs)} {'合' if good else '外れ'}")
    print(f"  IC1b {ok}/3")
    print("\n## IC2(Q11 の9層のうち母集団に入る層を AF3 がすべて拾う。1つでも拾わなければ止まる)")
    allk = {**U, **A}; inn = got = 0
    for a in csv.DictReader(open("data/q9/effect_lines_author_answers_20261117.csv")):
        k = key(a); tag = "/".join(k[0].split(chr(92))[-3:]) + f" {k[1]}"
        if k not in allk: print(f"  {tag}: 範囲の外(判じていない)"); continue
        inn += 1; h = af3(k, pan, ls, jn); got += h
        print(f"  {tag}: {'足す層' if k in A else 'Q11'} AF3 {'拾う' if h else '拾わない'} | 3条件 {three(k, ls, jn)} | 組: "
              + "; ".join(f"{p['panel_key']} n{p['n_long']} par{p['par_frac']} conv{p['conv_frac']} L{p['n_lines']}" for p in pan[k] if int(p['n_long']) >= 5))
    print(f"  IC2 {got}/{inn}(範囲の外 {9 - inn})→ {'通る(支持にしない)' if got == inn else '止まる'}")
    print("\n## 発火(set ごと)Q11 の母集団 / 足す層 —— NC4: effect/定規あり で足す層が 20 ポイント以上低ければ区画を疑う")
    for s in sorted({sset(r) for r in allk.values()}):
        row = []
        for name, S in (("Q11", U), ("足す", A)):
            ks = [k for k in S if sset(S[k]) == s]
            a = sum(af3(k, pan, ls, jn) for k in ks)
            row.append(f"{name} {a}/{len(ks)} ({a / len(ks):.0%})" if ks else f"{name} 0/0")
        print(f"  {s:16s} " + " | ".join(row))
    cell = Counter((an(r), af3(k, pan, ls, jn)) for k, r in allk.items())
    print("\n## AN × AF3 のセル(母集団全体)", {f"AN{int(a)}AF3{int(b)}": n for (a, b), n in sorted(cell.items())})


def draw():
    U, A, pan, ls, jn, add = load()
    allk = {**U, **A}
    skip_pages = {a["page_path"] for a in csv.DictReader(open("data/q9/effect_lines_author_answers_20261117.csv"))}
    work = lambda p: "\\".join(p.split("\\")[:4])
    cells = defaultdict(list)
    for k, r in allk.items():
        if k[0] in skip_pages: continue
        cells[(an(r), af3(k, pan, ls, jn))].append(k)
    rnd = random.Random(20261125); used = Counter(); out = []
    for c in sorted(cells):
        ks = sorted(cells[c]); rnd.shuffle(ks); pick = []
        adds = [k for k in ks if k in A]
        if adds: pick.append(adds[0]); used[work(adds[0][0])] += 1
        while len(pick) < 5:
            ks2 = [k for k in ks if k not in pick and k[0] not in {p[0] for p in pick}]
            ks2.sort(key=lambda k: used[work(k[0])]); k = ks2[0]; pick.append(k); used[work(k[0])] += 1
        out += [(c, k) for k in pick]
    with open(D29 + "draw20_20261125.csv", "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(["row", "page_path", "layer_id", "set", "AN", "AF3", "added"])
        for i, (c, k) in enumerate(out, 1):
            w.writerow([i, k[0], k[1], allk[k]["set"], int(c[0]), int(c[1]), int(k in A)])
    print("20行:", Counter((int(c[0]), int(c[1])) for c, _ in out), "足す層", sum(k in A for _, k in out),
          "作品フォルダー", len({work(k[0]) for _, k in out}), "頁", len({k[0] for _, k in out}))


if __name__ == "__main__":
    {"check": check, "draw": draw}[sys.argv[1]]()
