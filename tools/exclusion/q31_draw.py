"""Q31(doc/q31_effect_name_kuro_keshi_rect_union_registration_20261127.md): IC2 の既知のセル・母集団・20行(R 8 / O 8 / E1 4)。
落とした層は理由別に印字(規律9)。20行は写しの組の遅い方の頁を引かない。作者の答えは IC2 の既知のセルにだけ使う。"""
import csv, collections, random
exec(open("tools/exclusion/q31_dist.py").read().split("drop = collections.Counter(); L = []")[0])  # 表の読み込みと isrect を共有
key = lambda r: (r["page_path"], r["layer_id"])
feat = {}
for k in af3:
    b, g = bar.get(k), gs.get(k)
    if b is None or g is None or b["render_status"] != "描いた" or g["render_status"] != "描いた" or int(g["n_drawn"] or 0) == 0:
        continue
    nd = int(g["n_drawn"]); cs = comps.get(k, []); rc = [c for c in cs if isrect(c)]
    pb = int(g["n_pure_black"]) / nd
    nseg = sum(int(c["n_segments"] or 0) for c in cs if int(c["area"]) >= 400)
    kr = af3[k] == "0" and pb >= .9 and len(rc) >= 1
    feat[k] = dict(KR=int(kr), KR30=int(kr and nseg < 30), KS=int(af3[k] == "0" and sum(int(c["area"]) for c in rc) / nd >= .8),
                   pb=round(pb, 3), nrect=len(rc), nseg=nseg)

print("## IC2 既知のセル(作者の既存の答え)")
q30 = {r["row"]: r for r in csv.DictReader(open("data/q30_draw20_20261125.csv"))}
k = (q30["2"]["page_path"], q30["2"]["layer_id"])  # q30_02 = 作者「その他 ※黒消し」(Q30 追補4)
print("  黒消し q30_02", k[0].split("\\")[-3:], k[1], "AF3", af3.get(k), feat.get(k), "(期待 KR 1)")
print("  Q29 の黒消しの行 q29_02 は名前 `成人修正`(黒消し便1 の材料A)で Q31 の一覧に無い")
ka = [r for r in csv.DictReader(open("data/census/kakimoji_author_answers_20261125.csv")) if r["match"] == "描き文字と答えた"]
ks = [(key(r), feat.get(key(r))) for r in ka if af3.get(key(r)) == "0"]
print(f"  描き文字と答えた層のうち Q31 の一覧で AF3 0: {len(ks)}、KR 1: {sum(1 for _, f in ks if f and f['KR'])}(期待 0)、読めない {sum(1 for _, f in ks if not f)}")

pop = {key(r): r for r in csv.DictReader(open("data/census/q30_kakimoji_population_20261125.csv"))}
asked = {key(r) for r in csv.DictReader(open("data/q30_draw20_20261125.csv"))} | {key(r) for r in csv.DictReader(open("data/q29/draw20_20261125.csv"))}  # 一覧の後に作者が答えた層
drop = collections.Counter(); grp = collections.defaultdict(list)
for k in af3:
    p = pop.get(k, {}); why = None
    if k not in feat: why = "黒消しの列で読めない(打ち切り)"
    elif p.get("v_layer_kind") == "text": why = "テキストの層"
    elif p.get("empty_c") == "1": why = "空"
    elif p.get("permanently_excluded_page") == "1": why = "恒久除外"
    elif p.get("author_answer_in"): why = "作者の答えが在る"
    elif k in asked: why = "作者の答えが在る(Q29・Q30 の20行)"
    g = "E1" if af3[k] == "1" else ("R" if k in feat and feat[k]["KR"] else "O")
    if why: drop[(g, why)] += 1; continue
    grp[g].append((k, p))
for kk, v in sorted(drop.items()): print("  落とした", kk, v)
for g in ("R", "O", "E1"): print(f"母集団 {g} {len(grp[g])}(写しの遅い方を除くと {sum(1 for _, p in grp[g] if p.get('earliest_in_copy_group') != '0')})")

rnd = random.Random(20261127); used_w = set(); used_y = collections.Counter(); out = []
for g, m in (("R", 8), ("O", 8), ("E1", 4)):
    c = [(k, p) for k, p in grp[g] if p.get("earliest_in_copy_group") != "0"]; rnd.shuffle(c)
    pick = []
    while len(pick) < m and c:  # 1行ずつ: 使っていない作品フォルダー → 札の使用が少ない順(引いた順で同点を割る)
        i = min(range(len(c)), key=lambda j: (c[j][1].get("work_dir") in used_w, used_y[c[j][1].get("year_label")], j))
        k, p = c.pop(i); pick.append((k, p)); used_w.add(p.get("work_dir")); used_y[p.get("year_label")] += 1
    out += [(g, k, p) for k, p in pick]
with open("data/q31/q31_draw20_20261127.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year_label", "work_dir", "AF3", "KR", "KR30", "KS", "pure_black", "n_rect", "n_seg"])
    for i, (g, k, p) in enumerate(out, 1):
        ft = feat[k]; w.writerow([i, g, k[0], k[1], p.get("layer_name"), p.get("year_label"), p.get("work_dir"), af3[k], ft["KR"], ft["KR30"], ft["KS"], ft["pb"], ft["nrect"], ft["nseg"]])
print("20行:", collections.Counter(g for g, _, _ in out), "作品フォルダー", len({p.get('work_dir') for _, _, p in out}), "頁", len({k[0] for _, k, _ in out}), "札", len({p.get('year_label') for _, _, p in out}))
