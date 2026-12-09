"""Q39 結果: 群ごとの作者の答え、C1 の2つの分母、新旧、NC、名前ごと。印字 data/q39/q39_result_print_20261210.txt"""
import json, collections, re
D = "data/frames/q39_hearing/"
ans = {}
for l in open(D + "q39_back_tone_outside_names_20261209_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
BT = "背面処理のトーン"; UNK = {"分からない", "どれでもない"}
for g in "ABC":
    R = [r for r in arm if r["group"] == g]
    print(f"{g} {len(R)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in R)))
    for r in sorted(R, key=lambda r: (r["year"], r["layer_name"])):
        a = ans[r["id"]]
        print(f"  {r['id']} {r['src']} {r['year']:6} {r['page_path'].split(chr(92))[3]:14} 名前 {r['layer_name'][:14]:14} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
A = [r for r in arm if r["group"] == "A"]
ansd = [r for r in A if ans[r["id"]]["label"] not in UNK]
hit = sum(ans[r["id"]]["label"] == BT for r in A)
print(f"C1: 答えの残った行 {len(ansd)} / 背面処理 {sum(ans[r['id']]['label']==BT for r in ansd)} → (i) {hit}/{len(ansd)} = {hit/max(len(ansd),1):.0%} / (ii) {hit}/{len(A)} = {hit/len(A):.0%}")
for nm, f in [("新", lambda y: y[:4] >= "2020"), ("旧", lambda y: y[:4] < "2020")]:
    R = [r for r in A if f(r["year"])]; Rd = [r for r in R if ans[r["id"]]["label"] not in UNK]
    print(f"  {nm} {len(R)}行 答えの残った {len(Rd)} 背面処理 {sum(ans[r['id']]['label']==BT for r in Rd)}")
nc1 = [r for r in A if r["layer_name"] in ("線画", "背景")]; nc2 = [r for r in A if r["layer_name"] in ("effect", "射精")]
print("NC1 線画・背景", len(nc1), "背面処理", sum(ans[r["id"]]["label"] == BT for r in nc1))
print("NC2 effect・射精", len(nc2), "背面処理", sum(ans[r["id"]]["label"] == BT for r in nc2))
mat = re.compile(r"かけ網|^SE\d+|\D\d{3,4}$")
for nm, f in [("品番の形", lambda n: bool(mat.search(n))), ("品番の形でない", lambda n: not mat.search(n))]:
    R = [r for r in A if f(r["layer_name"])]
    print(f"名前の見た後の腕 {nm} {len(R)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in R)))
