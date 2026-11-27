"""Q32 結果: 群ごと・作品フォルダーごとに作者の答えを印字(登録の C1・NC1〜4・C2)。"""
import json, collections
D = "data/frames/q32_hearing/"
ans = {}
for l in open(D + "q32_effect_classes_20261128_answers.jsonl"):
    a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
import csv
dr = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/q31/q32_draw20_20261128.csv"))}
for g in ("C", "X", "O"):
    rs = [r for r in arm if r["group"] == g]
    print(f"\n## {g} {len(rs)}行:", dict(collections.Counter(ans[r["id"]]["label"] for r in rs)))
    for r in sorted(rs, key=lambda r: r["year_label"]):
        d = dr[(r["page_path"], r["layer_id"])]; a = ans[r["id"]]
        print(f"  {r['id']} {r['year_label']:6} {d['work_dir'].split(chr(92))[-1]:10} KS {d['KS']} 純黒 {d['pure_black']} 長方形 {d['n_rect']} 層の直線 {d['layer_straight']} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
