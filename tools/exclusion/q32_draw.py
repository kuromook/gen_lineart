"""Q32(doc/q32_effect_name_kuro_keshi_no_curve_registration_20261127.md): IC2・母集団・20行(C 10 / X 5 / O 5)。
Q31 の器具の読み込みと落とし方を共有し、Q31 の20行を足して落とす。落とした層は理由別に印字(規律9)。"""
import csv, collections, random
src = open("tools/exclusion/q31_draw.py").read().split("rnd = random.Random")[0]
exec(src.replace('print("## IC2', 'pass  # Q31 の IC2 は印字しない\nif 0: print("## IC2'))
q31used = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q31/q31_draw20_20261127.csv"))}

def lstraight(k):  # 層の直線の割合: 成分の straight_frac を perimeter で重み付け
    cs = [c for c in comps.get(k, []) if c["perimeter"] and c["straight_frac"]]
    P = sum(float(c["perimeter"]) for c in cs)
    return sum(float(c["straight_frac"]) * float(c["perimeter"]) for c in cs) / P if P else None
for k, f in feat.items():
    s = lstraight(k); f["lstr"] = round(s, 4) if s is not None else None
    f["KC"] = int(f["KR"] and s is not None and s >= .95)

print("\n## IC2 既知のセル")
k30 = (q30["2"]["page_path"], q30["2"]["layer_id"])
print("  黒消し q30_02 KC", feat[k30]["KC"], "層の直線", feat[k30]["lstr"], "(期待 1)")
print(f"  描き文字と答えた effect × AF3 0 の層 {len(ks)}: KC 1 = {sum(1 for k, _ in ks if feat.get(k, {}).get('KC'))}(期待 0)")

G = collections.defaultdict(list); d2 = collections.Counter()
for g in grp:
    for k, p in grp[g]:
        if k in q31used: d2["Q31 の20行"] += 1; continue
        f = feat[k]
        lab = "C" if f["KC"] else ("X" if f["KR"] else ("O" if af3[k] == "0" else "E1"))
        G[lab].append((k, p))
print("  落とした(Q31 の落とし方に足して)", dict(d2))
for g in ("C", "X", "O", "E1"):
    ok = [p for _, p in G[g] if p.get("earliest_in_copy_group") != "0"]
    print(f"母集団 {g} {len(G[g])}(写しの遅い方を除くと {len(ok)}、作品フォルダー {len({p.get('work_dir') for p in ok})})")

rnd = random.Random(20261128); used_w = collections.Counter(); used_y = collections.Counter(); out = []
for g, m, cap in (("C", 10, 2), ("X", 5, 1), ("O", 5, 1)):
    c = [(k, p) for k, p in G[g] if p.get("earliest_in_copy_group") != "0"]; rnd.shuffle(c)
    pick = []
    while len(pick) < m and c:
        okc = [j for j in range(len(c)) if used_w[c[j][1].get("work_dir")] < cap]
        if not okc: break
        i = min(okc, key=lambda j: (used_w[c[j][1].get("work_dir")], used_y[c[j][1].get("year_label")], j))
        k, p = c.pop(i); pick.append((k, p)); used_w[p.get("work_dir")] += 1; used_y[p.get("year_label")] += 1
    if len(pick) < m: print(f"  {g}: {m} 行に届かない({len(pick)})")
    out += [(g, k, p) for k, p in pick]
with open("data/q31/q32_draw20_20261128.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year_label", "work_dir", "AF3", "KC", "KR", "KS", "pure_black", "n_rect", "layer_straight"])
    for i, (g, k, p) in enumerate(out, 1):
        ft = feat[k]; w.writerow([i, g, k[0], k[1], p.get("layer_name"), p.get("year_label"), p.get("work_dir"), af3[k], ft["KC"], ft["KR"], ft["KS"], ft["pb"], ft["nrect"], ft["lstr"]])
print("20行:", collections.Counter(g for g, _, _ in out), "作品フォルダー", len({p.get('work_dir') for _, _, p in out}), "頁", len({k[0] for _, k, _ in out}), "札", len({p.get('year_label') for _, _, p in out}))
print("C の作品フォルダー:", collections.Counter(p.get("work_dir").split("\\")[-1] for g, _, p in out if g == "C"))
