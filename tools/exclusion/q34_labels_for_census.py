"""Q34 の作者の答え 20行を census の名前 effect の札の表と同じ列に。最新の答え。出力 outbox(git 追跡外)"""
import json, csv, collections, hashlib
D = "data/frames/q34_hearing/"
ans = {}
for l in open(D + "q34_effect_vs_kakimoji_20261129_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
assert all(r["id"] in ans for r in arm)
C = "/home/sh1/deepl/lineart-census/data/census_full/q31/q_effect_author_labels_20261128.csv"
have = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(C))}
COLS = ["page_path", "layer_id", "author_label", "comment", "label_source", "registration", "item_id", "copied_from_page", "author_class_v2"]
out = "outbox/q34_author_labels_20261210.csv"; rows = []
for r in arm:
    a = ans[r["id"]]
    rows.append(dict(page_path=r["page_path"], layer_id=str(r["layer_id"]), author_label=a["label"], comment=a.get("comment", ""), label_source="作者",
                     registration="q34", item_id=r["id"], copied_from_page="", author_class_v2=a["label"]))
keys = collections.Counter((x["page_path"], x["layer_id"]) for x in rows)
print("行", len(rows), "鍵の重複", sum(n > 1 for n in keys.values()), "census の表と重なる", len(set(keys) & have))
print(dict(collections.Counter(x["author_label"] for x in rows)), "群", dict(collections.Counter(r["group"] for r in arm)))
with open(out, "w", newline="") as f: w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
print(out, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
