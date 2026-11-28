"""Q33 結果: 便ごとに作者の札を印字(作品フォルダー・KS ごと)。札の表 data/q31/q33_kc_ruling_labels_20261128.csv を書く。"""
import json, collections, csv, os, sys
D = "data/frames/"
rows = []
for b, d, iid in (("1", "q33_hearing_b1/", "q33_kc_ruling_b1_20261128"), ("2", "q33_hearing_b2/", "q33_kc_ruling_b2_20261128")):
    f = D + d + iid + "_answers.jsonl"
    if not os.path.exists(f): print(f"{b}便: 答え無し"); continue
    ans = {}
    for l in open(f): a = json.loads(l); ans[a["item_id"]] = a
    for r in json.load(open(D + d + "arm_log.json")): rows.append((b, r, ans.get(r["id"])))
dr = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open("data/q31/q33_kc_ruling_20261128.csv"))}
print("札:", dict(collections.Counter(a["label"] for _, _, a in rows if a)))
for ks in ("1", "0"):
    s = [a["label"] for _, r, a in rows if a and dr[(r["page_path"], r["layer_id"])]["KS"] == ks]
    print(f"KS {ks}: {len(s)}行", dict(collections.Counter(s)))
for b, r, a in sorted(rows, key=lambda x: (x[0], dr[(x[1]["page_path"], x[1]["layer_id"])]["work_dir"])):
    d = dr[(r["page_path"], r["layer_id"])]
    print(f"  {b}便 {r['id']} {r['year_label']:6} {d['work_dir'].split(chr(92))[-1]:8} KS {d['KS']} 純黒 {d['pure_black']} 長方形 {d['n_rect']} → {a['label'] if a else '-'}" + (f"「{a['comment']}」" if a and a.get("comment") else ""))
with open("data/q31/q33_kc_ruling_labels_20261128.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "year_label", "work_dir", "batch", "item_id", "author_label", "comment", "KC", "KS"])
    for b, r, a in rows:
        d = dr[(r["page_path"], r["layer_id"])]
        w.writerow([r["page_path"], r["layer_id"], r["year_label"], d["work_dir"], b, r["id"], a["label"] if a else "", (a or {}).get("comment", ""), d["KC"], d["KS"]])
