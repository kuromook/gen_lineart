"""Q42 結果(登録 + 追補1)。IC1・IC1b・IC2 → 腕 N0・L0・P1〜P3 の balanced accuracy(T1・T2・合わせて、時期・作品)、NC、P4 の分布。
印字 data/q42/q42_result_print_20261211.txt"""
import csv, json, collections, io, contextlib, os
os.makedirs("data/q42", exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("tools/exclusion/q34_draw.py").read().split("late = lambda p")[0])
EB = lambda k: (feat[k]["lstr"] or 0) >= .97 and .10 <= (feat[k]["pb"] or 0) < .95
K4 = lambda r: (r["page_path"], r["layer_id"], r["panel_layer_id"], r["comp_idx"])
S = {K4(r): r for r in csv.DictReader(open("data/census/q42_panel_stats_20261211/q42_panel_stats_v1_20261211.csv"))}
pop = {K4(r): r for r in csv.DictReader(open("data/q41/q41_population_20261210.csv"))}
f = lambda x: float(x) if x not in ("", None) else None
EF, KM = "効果線", "描き文字・動きの線"
print("## IC1(登録どおり、追補1で記録済み): r08 0.86 中 / r22 0.56 外")
d = [abs(f(S[k]["n_ink_in"]) / max(f(S[k]["n_ink_layer"]), 1) - float(pop[k]["ink_frac_of_layer"])) for k in S if f(S[k]["n_ink_in"])]
ok = sum(x <= .10 for x in d)
print(f"## IC1b: 層の墨のうちコマの割合、差 ≤ .10 の行 {ok}/{len(d)} = {ok/len(d):.1%}(9割以上で読む)。最大の差 {max(d):.3f}")
if ok / len(d) < .9: raise SystemExit("IC1b 外れ —— 読まない")
# 正解
ans = {}
for l in open("data/frames/q41_hearing/q41_effect_layers_per_panel_20261210_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open("data/frames/q41_hearing/arm_log.json"))
drop = collections.Counter(); T = {}
for r in arm:
    k = K4(r); lab = ans[r["id"]]["label"]
    if lab not in (EF, KM): drop[f"T1: 作者 {lab}"] += 1; continue
    T[k] = ("T1", lab)
nk = collections.Counter((k[0], k[1]) for k, r in pop.items() if int(r["ink_in"]) > 200)
for k, r in pop.items():
    if int(r["ink_in"]) <= 200 or nk[(k[0], k[1])] != 1: continue
    if r["layer_label"] not in (EF, KM): continue
    if k in T: drop["T2: T1 と重なる(T1 の札を使う)"] += 1; continue
    T[k] = ("T2", r["layer_label"])
for k in list(T):
    s = S[k]
    if s["content_same_older"] == "1": drop["中身が同じ頁の古い方"] += 1; del T[k]; continue
    if not f(s["n_ink_in"]): drop["原寸でコマの中の墨 0"] += 1; del T[k]
# Q が見つけた中身の同じらしい組(census v1 の組の外): 同じ作品名・頁名・層・コマで墨が 1% 以内 → 片方を外す(基盤 12-10 の暫定の形)。新しい札を残し、同点は path の辞書順で後(kids unmerged を残した)
sig = collections.defaultdict(list)
for k in T:
    pp = k[0].split("\\"); sig[(pp[3], pp[-1], k[1], k[2], k[3])].append(k)
for g, ks in sig.items():
    if len(ks) < 2: continue
    ks = sorted(ks, key=lambda k: (k[0].split("\\")[2], k[0]), reverse=True); a = f(S[ks[0]]["n_ink_in"])
    for k in ks[1:]:
        if abs(f(S[k]["n_ink_in"]) - a) <= .01 * a:
            print("  中身の同じらしい組(Q が見つけた):", ks[0][0], "を残し", k[0], "を外す"); drop["中身の同じらしい組の片方(Q が見つけた、census v1 の外)"] += 1; del T[k]
print("落とした:", dict(drop))
print("評価の行:", dict(collections.Counter(T.values())))
# IC2
t2 = [k for k, (t, _) in T.items() if t == "T2"]
ic2 = sum(f(S[k]["n_ink_in"]) >= .5 * f(S[k]["n_ink_layer"]) for k in t2)
print(f"## IC2: T2 で n_ink_in ≥ 層の .5 が {ic2}/{len(t2)} = {ic2/len(t2):.0%}(9割以上で読む)")
if ic2 / len(t2) < .9: raise SystemExit("IC2 外れ —— 読まない")
arms = {"N0": lambda k: False,
        "L0": lambda k: EB((k[0], k[1])) if (k[0], k[1]) in feat else None,
        "P1": lambda k: f(S[k]["edge_touch_frac"]) >= .50,
        "P2": lambda k: (f(S[k]["ink_bbox_frac"]) or 0) >= .50,
        "P3": lambda k: f(S[k]["edge_touch_frac"]) >= .50 and (f(S[k]["straight_frac_w"]) or 0) >= .95}
def bacc(arm, keys):
    tp = sum(1 for k in keys if T[k][1] == EF and arm(k)); ne = sum(T[k][1] == EF for k in keys)
    tn = sum(1 for k in keys if T[k][1] == KM and arm(k) is False); nk_ = sum(T[k][1] == KM for k in keys)
    nn = sum(arm(k) is None for k in keys)
    return (tp / ne if ne else float("nan")), (tn / nk_ if nk_ else float("nan")), ne, nk_, nn
yr = lambda k: (k[0].split("\\")[2])
sets = {"T1": [k for k in T if T[k][0] == "T1"], "T2": [k for k in T if T[k][0] == "T2"], "合わせ": list(T),
        "合わせ 〜2019": [k for k in T if yr(k)[:4] < "2020"], "合わせ 2020〜": [k for k in T if yr(k)[:4] >= "2020"]}
for nm, ks in sets.items():
    print(f"\n## {nm}({len(ks)}行)")
    for a, fn in arms.items():
        re_, rk, ne, nk_, nn = bacc(fn, ks)
        print(f"  {a}: 効果線の再現 {re_:.2f}(/{ne}) 描き文字・動きの線の再現 {rk:.2f}(/{nk_}) → balanced {(re_+rk)/2:.3f}" + (f" 読めない {nn}" if nn else ""))
print("\n## 行ごと(合わせ)")
for k in sorted(T, key=lambda k: (T[k][1], yr(k))):
    s = S[k]
    print(f"  {T[k][0]} {T[k][1]:10} {yr(k):6} {k[0].split(chr(92))[3]:12} L{k[1]:>4} コマ {k[2]}/{k[3]} 墨 {int(f(s['n_ink_in'])):>8} 縁 {f(s['edge_touch_frac']):.2f} 広がり {f(s['ink_bbox_frac']):.2f} 直線 {s['straight_frac_w'] or '-':>6} 揃い {f(s['orient_coherence']):.2f} 集まり差 " + (f"{f(s['converge_score'])-f(s['converge_baseline']):+.2f}" if s['converge_score'] else "-") + f" L0 {arms['L0'](k)}")
km = [k for k in T if T[k][1] == KM]
print(f"\nNC1: 描き文字・動きの線の行で P1 = 1 が {sum(arms['P1'](k) for k in km)}/{len(km)}(予想 2割以下)")
unk = [r for r in arm if ans[r["id"]]["label"] == "分からない"]
print("NC2: Q41 の分からない行の P1 の値:", [(r["id"], S[K4(r)]["edge_touch_frac"], S[K4(r)]["n_ink_in"]) for r in unk])
print("\n## P4(棒に掛けない): 札ごとの分布(中央)")
for lab in (EF, KM):
    ks = [k for k in T if T[k][1] == lab]
    for col in ("orient_coherence",):
        v = sorted(f(S[k][col]) for k in ks if S[k][col]); print(f"  {lab} {col} 中央 {v[len(v)//2]:.2f}")
    v = sorted(f(S[k]["converge_score"]) - f(S[k]["converge_baseline"]) for k in ks if S[k]["converge_score"]); print(f"  {lab} converge 差 中央 {v[len(v)//2]:+.2f} 行 {len(v)}")
