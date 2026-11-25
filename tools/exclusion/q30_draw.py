"""Q30(doc/q30_kakimoji_effect_name_not_effect_lines_registration_20261125.md): IC1・母集団・20行。
落とした層は理由別に印字(規律9)。20行は写しの遅い方の頁を引かない(同じ画を二度見せない)。"""
import csv, collections, random
P = "data/census/q30_kakimoji_population_20261125.csv"
rows = list(csv.DictReader(open(P)))
print("一覧", len(rows), collections.Counter(r["target"] for r in rows))
# IC1: 作者の既存の答え(描き文字と答えた層)
K = list(csv.DictReader(open("data/census/kakimoji_author_answers_20261125.csv")))
pos = {(r["page_path"], r["layer_id"]) for r in K if r["match"] == "描き文字と答えた"}  # census の読み(語の一致)
idx = {(r["page_path"], r["layer_id"]): r for r in rows}
def isN(r): return r["target"] == "kaki_name" and r["starts_shita"] != "1"
def isE0(r): return r["target"] == "effect_af3" and r["effect_line_guess_af3"] == "0"
n = sum(1 for k in pos if k in idx and isN(idx[k])); e0 = sum(1 for k in pos if k in idx and isE0(idx[k]))
print(f"IC1 作者が描き文字と答えた層 {len(pos)}: N {n}(期待 18)/ effect×AF3 0 {e0}(期待 7)")
drop = collections.Counter(); grp = collections.defaultdict(list)
for r in rows:
    g = "N" if isN(r) else ("E0" if isE0(r) else ("E1" if r["target"] == "effect_af3" else "下絵で始まる"))
    if g == "下絵で始まる": drop[(g, "下絵で始まる名前")] += 1; continue
    why = None
    if r["v_layer_kind"] == "folder": why = "フォルダー"
    elif r["v_layer_kind"] == "text": why = "テキストの層"
    elif r["empty_c"] == "": why = "空の印なし(" + (r["empty_c_why"] or "?")[:20] + ")"
    elif r["empty_c"] == "1": why = "空"
    elif r["empty_c_format5"] == "1": why = "形式5(調査中)"
    elif r["permanently_excluded_page"] == "1": why = "恒久除外"
    elif r["author_answer_in"]: why = "作者の答えが在る"
    if why: drop[(g, why)] += 1; continue
    grp[g].append(r)
for k, v in sorted(drop.items()): print("  落とした", k, v)
for g in ("N", "E0", "E1"): print(f"母集団 {g} {len(grp[g])}")
rnd = random.Random(20261125); used = collections.Counter(); out = []
for g, m in (("E0", 10), ("E1", 5), ("N", 5)):
    c = [r for r in grp[g] if r["earliest_in_copy_group"] != "0"]; rnd.shuffle(c)
    byy = collections.defaultdict(list)
    for r in c: byy[r["year_label"]].append(r)
    ys = sorted(byy); rnd.shuffle(ys); pick = []; i = 0
    while len(pick) < m:
        y = ys[i % len(ys)]; i += 1
        cand = [r for r in byy[y] if r["page_path"] not in {p["page_path"] for p in pick} | {r2["page_path"] for _, r2 in out}]
        if not cand: continue
        cand.sort(key=lambda r: used[r["work_dir"]]); r = cand[0]
        if used[r["work_dir"]] and any(not used[x["work_dir"]] for y2 in ys for x in byy[y2]) and i < 200: continue
        pick.append(r); used[r["work_dir"]] += 1
    out += [(g, r) for r in pick]
with open("data/q30_draw20_20261125.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year_label", "work_dir"])
    for i, (g, r) in enumerate(out, 1): w.writerow([i, g, r["page_path"], r["layer_id"], r["layer_name"], r["year_label"], r["work_dir"]])
print("20行", collections.Counter(g for g, _ in out), "作品フォルダー", len({r["work_dir"] for _, r in out}), "頁", len({r["page_path"] for _, r in out}))
print("札", sorted(collections.Counter(r["year_label"] for _, r in out).items()))
