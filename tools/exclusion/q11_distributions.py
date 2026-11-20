"""Q11: T_n・T_s を決める前の印字(登録 doc/q11_effect_lines_per_panel_registration_20261119.md、追補1〜3)。
作者の答えは読まない(IC2 の9層は別の段で印字する)。
出すもの:
  1. sha と母集団の前後(前の便 / _v2 で「コマの形を使えた層」)を set ごとに
  2. 集中の組(長い線分 5本以上・par < 0.8・conv >= 0.8)の n_lines の分布を、定規の種類 × set ごとに
  3. 候補の T_n ごとに、流線・集中線の長さの割合 s の分布(層の3条件を満たす層だけ)
"""
import csv, hashlib, sys
from collections import Counter, defaultdict
import numpy as np

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
D = "data/q11/"
L1, L2 = D + "q11_per_panel_layers_20261120.csv", D + "q11_per_panel_layers_v2_20261120.csv"
P2 = D + "q11_per_panel_panels_v2_20261120.csv"
LS, JN, RK = "data/q9/q9_line_stats_20261118.csv", "data/q9/q9_junction_20261119.csv", "data/q9/ruler_kind_layers_20261118.csv"
for p in (L1, L2, P2, LS, JN, RK): print(f"sha256 {p.split('/')[-1]} {sha(p)}")
key = lambda r: (r["page_path"], r["layer_id"])
sset = lambda r: r["set"].split(":", 1)[1]

def usable(r): return (not r["reason"]) and r["koma_source"] != "" and r["koma_note"] == ""
lay1 = list(csv.DictReader(open(L1))); lay2 = list(csv.DictReader(open(L2)))
print("\n## 1. 母集団(コマの形を使えた層)の前後")
c1 = Counter(sset(r) for r in lay1 if usable(r)); c2 = Counter(sset(r) for r in lay2 if usable(r))
for s in sorted(set(c1) | set(c2)): print(f"  {s:16s} 前 {c1[s]:5d} → 後 {c2[s]:5d}")
print(f"  {'計':16s} 前 {sum(c1.values()):5d} → 後 {sum(c2.values()):5d}")
why = Counter(r["reason"] or (r["koma_note"] or "使えた") for r in lay2)
print("  _v2 の層の訳: " + " / ".join(f"{k} {v}" for k, v in why.most_common()))

rk = {key(r): r for r in csv.DictReader(open(RK))}
def rgroup(k):
    q = rk.get(k)
    if q is None: return "定規なし"
    em = int(q["n_Emit"] or 0) + int(q["n_CurveEmit"] or 0); pe = int(q["n_Perspective"] or 0)
    pa = int(q["n_Parallel"] or 0) + int(q["n_CurveParallel"] or 0)
    if em and not pe: return "放射線"
    if pe and not em: return "パース"
    if em and pe: return "放射線+パース"
    if pa: return "平行線だけ"
    return "定規(他)"
ls = {key(r): r for r in csv.DictReader(open(LS))}
jn = {key(r): r for r in csv.DictReader(open(JN))}
U = {key(r): r for r in lay2 if usable(r)}
pan = defaultdict(list)
for r in csv.DictReader(open(P2)):
    if key(r) in U: pan[key(r)].append(r)

def f(x): return float(x) if x not in ("", None) else 0.0
print("\n## 2. 集中の組(n_long >= 5, par < 0.8, conv >= 0.8)の n_lines。分位 p10/p25/p50/p75/p90")
grp = defaultdict(list); grp_out = defaultdict(list)
for k, ps in pan.items():
    for p in ps:
        if int(p["n_long"]) >= 5 and f(p["par_frac"]) < 0.8 and f(p["conv_frac"]) >= 0.8:
            (grp_out if p["panel_key"] == "outside" else grp)[(sset(U[k]), rgroup(k))].append(int(p["n_lines"]))
for name, G in (("コマの組", grp), ("コマの外の組(参考)", grp_out)):
    print(f"\n### {name}")
    for g in sorted(G):
        v = np.array(G[g]); print(f"  {g[0]:16s} {g[1]:10s} n={len(v):4d}  " + " / ".join(f"{x:.0f}" for x in np.percentile(v, [10, 25, 50, 75, 90])))
print("\n### 度数(コマの組、全 set): n_lines の区間ごと  放射線 / パース / 定規なし")
edges = [0, 5, 10, 15, 20, 30, 40, 60, 80, 120, 200, 10**9]
for a, b in zip(edges[:-1], edges[1:]):
    cnt = [sum(1 for g, v in grp.items() if g[1] == rg for x in v if a <= x < b) for rg in ("放射線", "パース", "定規なし")]
    print(f"  [{a:3d},{b if b < 10**9 else '∞'}) " + " / ".join(f"{c:4d}" for c in cnt))

print("\n## 3. 層の3条件(len_p50>=60, seg_len_per_drawn>=0.4, junction_per_len<=10)を満たす層の s の分布")
def three(k):
    a, j = ls.get(k), jn.get(k)
    if a is None or j is None or a["reason"] or j["reason"]: return False
    return f(a["len_p50"]) >= 60 and f(a["seg_len_per_drawn"]) >= 0.4 and f(j["junction_per_len"]) <= 10
T3 = [k for k in U if three(k)]
print(f"  3条件を満たす層 {len(T3)} / {len(U)}(set: " + ", ".join(f"{s} {n}" for s, n in sorted(Counter(sset(U[k]) for k in T3).items())) + ")")
def s_of(k, tn, pers_as_conv=False):
    tot = sum(f(p["len_sum"]) for p in pan[k]); good = 0.0; hit = False
    for p in pan[k]:
        if int(p["n_long"]) < 5: continue
        if f(p["par_frac"]) >= 0.8: ok = True
        elif f(p["conv_frac"]) >= 0.8: ok = pers_as_conv or int(p["n_lines"]) >= tn
        else: ok = False
        if ok: good += f(p["len_sum"]); hit = True
    return (good / tot if tot else 0.0), hit
for tn in (10, 15, 20, 30):
    print(f"\n### T_n = {tn}: 流線・集中線の組が1つ以上ある層の s の分位 p10/p25/p50/p75/p90 と、s >= 0.3/0.5/0.7 の層の数")
    for s in sorted(set(sset(U[k]) for k in T3)):
        ss = [s_of(k, tn) for k in T3 if sset(U[k]) == s]; v = np.array([x for x, h in ss if h])
        if not len(v): print(f"  {s:16s} 該当 0 / {len(ss)}"); continue
        print(f"  {s:16s} 組あり {len(v):4d}/{len(ss):4d}  " + " / ".join(f"{x:.2f}" for x in np.percentile(v, [10, 25, 50, 75, 90]))
              + "  | " + " / ".join(str(int((v >= t).sum())) for t in (0.3, 0.5, 0.7)))

print("\n## 4. 候補 (T_n, T_s) での発火(set ごと、母集団 = コマの形を使えた層)。AF3 / AF3-noP / AF-A")
TN, TS = (int(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (15, 0.5)
print(f"  T_n = {TN}, T_s = {TS}")
T3s = set(T3)
def af3(k, noP=False):
    if k not in T3s: return False
    s, h = s_of(k, TN, noP); return h and s >= TS
for s in sorted(set(sset(r) for r in U.values())):
    ks = [k for k in U if sset(U[k]) == s]
    a, b, c = sum(af3(k) for k in ks), sum(af3(k, True) for k in ks), sum(k in T3s for k in ks)
    print(f"  {s:16s} {len(ks):5d} 層: AF3 {a:4d} ({a/len(ks):.0%}) / AF3-noP {b:4d} / AF-A {c:4d}")
print("  集中の組がパース線に回った組の数(T_n 未満、3条件を満たす層の中): "
      + str(sum(1 for k in T3 for p in pan[k] if int(p['n_long']) >= 5 and f(p['par_frac']) < 0.8 and f(p['conv_frac']) >= 0.8 and int(p['n_lines']) < TN)))

print("\n## 5. IC2 既知の9層(器具の下限。8層未満で止まる。通っても支持にしない)")
lay2i = {key(r): r for r in lay2}; got = 0
for a in csv.DictReader(open("data/q9/effect_lines_author_answers_20261117.csv")):
    k = key(a); r = lay2i.get(k); tag = "/".join(k[0].split(chr(92))[-3:]) + f" {k[1]}"
    if r is None: print(f"  {tag}: 一覧に無い"); continue
    if k not in U: print(f"  {tag}: 母集団の外({r['reason'] or r['koma_note']})"); continue
    hit = af3(k); got += hit
    a3, j = ls[k], jn[k]
    print(f"  {tag}: AF3 {'拾う' if hit else '拾わない'} | 3条件 {k in T3s} (p50 {a3['len_p50']}, spd {a3['seg_len_per_drawn']}, jpl {j['junction_per_len']}) | 組: "
          + "; ".join(f"{p['panel_key'][-6:]} n{p['n_long']} par{p['par_frac']} conv{p['conv_frac']} L{p['n_lines']}" for p in pan[k] if int(p['n_long']) >= 5))
print(f"  AF3 が拾う: {got} / 9")
