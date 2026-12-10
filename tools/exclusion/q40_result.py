"""Q40 結果: 群ごとの作者の答え、C1 の2つの分母、新旧、NC、C2。印字 data/q40/q40_result_print_20261210.txt"""
import json, collections, csv
D = "data/frames/q40_hearing/"
ans = {}
for l in open(D + "q40_effect_lines_band_20261210_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a  # 最新の答え(選び直しは後の行)
arm = json.load(open(D + "arm_log.json"))
dr = {r["q"]: r for r in csv.DictReader(open("data/q40/q40_draw30_20261210.csv"))}
EF = "効果線"; UNK = {"分からない", "どれでもない"}
for g in "ABC":
    R = [r for r in arm if r["group"] == g]
    print(f"{g} {len(R)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in R)))
    for r in sorted(R, key=lambda r: (r["year_label"], float(dr[r["src"]]["pure_black"]))):
        a = ans[r["id"]]; d = dr[r["src"]]
        print(f"  {r['id']} {r['src']} {r['year_label']:6} {r['page_path'].split(chr(92))[3]:14} 純黒 {float(d['pure_black']):.3f} 直線 {float(d['layer_straight']):.4f} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
A = [r for r in arm if r["group"] == "A"]
ansd = [r for r in A if ans[r["id"]]["label"] not in UNK]
hit = sum(ans[r["id"]]["label"] == EF for r in A)
print(f"C1: 答えの残った行 {len(ansd)} → (i) {hit}/{len(ansd)} = {hit/max(len(ansd),1):.0%} / (ii) {hit}/{len(A)} = {hit/len(A):.0%}")
for nm, f in [("新(2020〜)", lambda y: y[:4] >= "2020"), ("旧(〜2019)", lambda y: y[:4] < "2020")]:
    R = [r for r in A if f(r["year_label"])]; Rd = [r for r in R if ans[r["id"]]["label"] not in UNK]
    print(f"  {nm} {len(R)}行 答えの残った {len(Rd)} 効果線 {sum(ans[r['id']]['label']==EF for r in Rd)}")
print("NC1 A で その他(線画・フキダシ等)", sum(ans[r["id"]]["label"] == "その他" for r in A), "(予想 ≤ 2、一言は上)")
print("NC2 A で 描き文字・動きの線", sum(ans[r["id"]]["label"] == "描き文字・動きの線" for r in A), "(予想 ≤ 3)")
for g in "BC":
    R = [r for r in arm if r["group"] == g]
    print(f"C2 {g}: 効果線 {sum(ans[r['id']]['label']==EF for r in R)}/{len(R)}(≥ 3 なら帯は効果線を落としている)")
