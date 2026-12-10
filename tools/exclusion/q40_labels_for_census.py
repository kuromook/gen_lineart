"""Q40 の作者の答え 29行 + 中身が同じ頁の写し 1行(q40_18 ← q40_17)を census の名前 effect の札の表と同じ列に。最新の答え。出力 outbox(git 追跡外)"""
import json, csv, collections, hashlib
D = "data/frames/q40_hearing/"
ans = {}
for l in open(D + "q40_effect_lines_band_20261210_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
assert all(r["id"] in ans for r in arm)
C = "/home/sh1/deepl/lineart-census/data/census_full/q31/q_effect_author_labels_20261128.csv"
have = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(C))}
COLS = ["page_path", "layer_id", "author_label", "comment", "label_source", "registration", "item_id", "copied_from_page", "author_class_v2"]
out = "outbox/q40_author_labels_20261210.csv"; rows = []
for r in arm:
    a = ans[r["id"]]
    rows.append(dict(page_path=r["page_path"], layer_id=str(r["layer_id"]), author_label=a["label"], comment=a.get("comment", ""), label_source="作者",
                     registration="q40", item_id=r["id"], copied_from_page="", author_class_v2=a["label"]))
dr = {r["q"]: r for r in csv.DictReader(open("data/q40/q40_draw30_20261210.csv"))}
src = next(x for x, r in zip(rows, arm) if r["src"] == "q40_17"); d18 = dr["q40_18"]
assert d18["layer_id"] == src["layer_id"]
rows.append(dict(src, page_path=d18["page_path"], comment="", label_source="写しから(作者は見ていない。中身が同じ頁 census v1 cs00500)", copied_from_page=src["page_path"]))
keys = collections.Counter((x["page_path"], x["layer_id"]) for x in rows)
print("行", len(rows), "鍵の重複", sum(n > 1 for n in keys.values()), "census の表と重なる", len(set(keys) & have))
print(dict(collections.Counter(x["author_label"] for x in rows)), "群", dict(collections.Counter(r["group"] for r in arm)))
with open(out, "w", newline="") as f: w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
print(out, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
