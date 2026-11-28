"""Q31〜Q33 の作者の答え(名前 effect の層 68行)と、KS 1 の写しの遅い方 15層の一覧を census 向けに書く。
写しの組から最も早い頁の層を引くのは census(Q は写しの組の鍵を持たない)。"""
import csv, json, collections
H = [("q31", "data/frames/q31_hearing/", "q31_effect_classes_20261127"),
     ("q32", "data/frames/q32_hearing/", "q32_effect_classes_20261128"),
     ("q33", "data/frames/q33_hearing_b1/", "q33_kc_ruling_b1_20261128"),
     ("q33", "data/frames/q33_hearing_b2/", "q33_kc_ruling_b2_20261128")]
out = []
for q, d, iid in H:
    ans = {}
    for l in open(d + iid + "_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
    for r in json.load(open(d + "arm_log.json")):
        a = ans[r["id"]]; out.append([r["page_path"], r["layer_id"], q, iid, r["id"], a["label"], (a.get("comment") or "").replace("\n", " ")])
keys = [(o[0], o[1]) for o in out]; assert len(keys) == len(set(keys)), "重複"
with open("outbox/q_effect_layer_author_labels_q31_q33_20261128.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "registration", "interview_id", "item_id", "author_label", "comment"]); w.writerows(out)
print("答え", len(out), dict(collections.Counter(o[5] for o in out)))
src = open("tools/exclusion/q32_draw.py").read().split("rnd = random.Random(20261128)")[0]
exec(src)
late = [(k, p) for g in G for k, p in G[g] if feat[k]["KS"] and p.get("earliest_in_copy_group") == "0"]
with open("outbox/q_effect_ks1_copy_late_layers_20261128.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "year_label", "copy_group_size", "KC", "KS"])
    for k, p in late: w.writerow([k[0], k[1], p.get("year_label"), p.get("copy_group_size"), feat[k]["KC"], feat[k]["KS"]])
print("KS 1 の写しの遅い方", len(late))
