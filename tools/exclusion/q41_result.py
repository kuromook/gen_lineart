"""Q41 結果: 群ごとの答え、IC2、C1(P1 の2つの分母)、NC、C2(層ごと)。印字 data/q41/q41_result_print_20261210.txt"""
import json, collections
D = "data/frames/q41_hearing/"
ans = {}
for l in open(D + "q41_effect_layers_per_panel_20261210_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
UNK, NONE = "分からない", "どれでもない"
lab = lambda r: ans[r["id"]]["label"]
for g in "SEK":
    R = [r for r in arm if r["group"] == g]
    print(f"{g} {len(R)}行:", dict(collections.Counter(lab(r) for r in R)))
    for r in sorted(R, key=lambda r: (r["page_path"], r["layer_id"], int(r["comp_idx"]))):
        a = ans[r["id"]]
        print(f"  {r['id']} {r['year_label']:6} {r['work']:12} 層 {r['layer_id']:>4} コマ {r['panel_layer_id']}/{r['comp_idx']} 墨 {r['ink_in']:>6} 層の札 {r['layer_label']} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
S = [r for r in arm if r["group"] == "S"]
print("IC2: S でコマの札 = 層の札", sum(lab(r) == r["layer_label"] for r in S), "/", len(S), "(期待 2/2)")
known = [r for r in arm if lab(r) != UNK]; one = [r for r in arm if lab(r) not in (UNK, NONE)]
print(f"C1 P1: (i) {len(one)}/{len(known)} = {len(one)/max(len(known),1):.0%} / (ii) {len(one)}/{len(arm)} = {len(one)/len(arm):.0%}")
for g in "EK":
    R = [r for r in arm if r["group"] == g]; Rk = [r for r in R if lab(r) != UNK]
    print(f"  {g}: 1つの種類 {sum(lab(r) not in (UNK, NONE) for r in R)} / 分からない除く {len(Rk)} / 全 {len(R)}")
for nm, f in [("2020〜", lambda y: y[:4] >= "2020"), ("〜2019", lambda y: y[:4] < "2020")]:
    R = [r for r in arm if f(r["year_label"])]; Rk = [r for r in R if lab(r) != UNK]
    print(f"  {nm} {len(R)}行 分からない除く {len(Rk)} 1つの種類 {sum(lab(r) not in (UNK, NONE) for r in R)}")
EK = [r for r in arm if r["group"] in "EK"]
print("NC1: E・K で どれでもない", sum(lab(r) == NONE for r in EK), "(予想 ≤ 4) / NC2: 分からない", sum(lab(r) == UNK for r in arm), "(予想 ≤ 3)")
by = collections.defaultdict(list)
for r in EK: by[(r["page_path"], r["layer_id"], r["layer_label"])].append(lab(r))
split = 0
for k, v in by.items():
    vv = [x for x in v if x != UNK]; s = len(set(vv)) > 1; split += s
    print(f"  層 {k[0].split(chr(92))[3]} L{k[1]} 層の札 {k[2]} → コマ {v}" + (" 割れた" if s else ""))
d = [r for r in EK if lab(r) not in (UNK,)]
print(f"C2: 層の中でコマの札が割れた層 {split}/{len(by)} / コマの札 ≠ 層の札(分からない除く) {sum(lab(r) != r['layer_label'] for r in d)}/{len(d)} = {sum(lab(r) != r['layer_label'] for r in d)/max(len(d),1):.0%}")
