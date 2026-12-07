"""Q36 結果: 群ごと・行ごとに作者の答え(最新の行)を印字(登録の C1・NC・C2)。"""
import json, collections, csv
D = "data/frames/q36_hearing/"
ans = {}
for l in open(D + "q36_kuro_keshi_small_20261208_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a  # 後の行が勝つ
dr = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/q35/q36_draw30_20261207.csv"))}
arm = json.load(open(D + "arm_log.json"))
for g in "ABCD":
    rs = [r for r in arm if r["group"] == g]
    print(f"\n## {g} {len(rs)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in rs)))
    for r in sorted(rs, key=lambda r: r["year"]):
        d = dr[(r["page_path"], r["layer_id"])]; a = ans[r["id"]]
        print(f"  {r['id']} {r['src']} {d['year']:6} {d['era']} {d['work']:14} 名前 {d['layer_name']} / 純黒 {d['pure_black']} 頁比 {d["page_frac"]} 名前の腕 {d["name_arm"]} 長方形 {d['n_rect']} 画素 {d['n_drawn']} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
