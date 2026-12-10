"""Q41 の作者の答え 30行(層 × コマ)を census へ。最新の答え。出力 outbox(git 追跡外)"""
import json, csv, collections, hashlib
D = "data/frames/q41_hearing/"
ans = {}
for l in open(D + "q41_effect_layers_per_panel_20261210_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json")); assert all(r["id"] in ans for r in arm)
COLS = ["page_path", "layer_id", "panel_layer_id", "comp_idx", "panel_bbox", "author_label", "comment", "label_source", "registration", "item_id", "layer_author_label"]
rows = [dict(page_path=r["page_path"], layer_id=r["layer_id"], panel_layer_id=r["panel_layer_id"], comp_idx=r["comp_idx"], panel_bbox=r["bbox"],
             author_label=ans[r["id"]]["label"], comment=ans[r["id"]].get("comment", ""), label_source="作者(層 × コマの切り抜き)",
             registration="q41", item_id=r["id"], layer_author_label=r["layer_label"]) for r in arm]
k = collections.Counter((x["page_path"], x["layer_id"], x["panel_layer_id"], x["comp_idx"]) for x in rows)
print("行", len(rows), "鍵の重複", sum(n > 1 for n in k.values()), dict(collections.Counter(x["author_label"] for x in rows)))
out = "outbox/q41_author_panel_labels_20261210.csv"
with open(out, "w", newline="") as f: w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
print(out, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
