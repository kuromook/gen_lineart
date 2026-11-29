"""Q34 結果: 群ごと・行ごとに作者の答えを印字(登録の C1・C2・NC・C3)。"""
import json, collections, csv
D = "data/frames/q34_hearing/"
ans = {}
for l in open(D + "q34_effect_vs_kakimoji_20261129_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
dr = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/q31/q34_draw20_20261129.csv"))}
arm = json.load(open(D + "arm_log.json"))
for g in "HLP":
    rs = [r for r in arm if r["group"] == g]
    print(f"\n## {g} {len(rs)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in rs)))
    for r in sorted(rs, key=lambda r: r["year_label"]):
        d = dr[(r["page_path"], r["layer_id"])]; a = ans[r["id"]]
        print(f"  {r['id']} {r['year_label']:6} {d['work_dir'].split(chr(92))[-1]:12} 純黒 {d['pure_black']} 直線 {d['layer_straight']} 本数 {d['n_seg']} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
