"""Q39 の作者の札 30行(census の札の表と同じ列)と、S1 の推測の一覧(名前の外 205層)。出力 outbox へ(git 追跡外)"""
import json, csv, hashlib
exec(open("tools/exclusion/q39_draw.py").read().split("rnd = random.Random")[0].replace("print(", "(lambda *a, **k: None)("))
D = "data/frames/q39_hearing/"
ans = {}
for l in open(D + "q39_back_tone_outside_names_20261209_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
COLS = ["page_path", "layer_id", "author_label", "comment", "label_source", "registration", "item_id", "copied_from_page", "author_class_v2", "name_population"]
def cls(a):
    if a["label"] == "背面処理のトーン": return "背面処理"
    if a["label"] == "その他" and "背面処理" in a.get("comment", ""): return "背面処理"  # ユーザー 12-10: 背面処理のベタも同じ区分
    return a["label"]
out = "outbox/q39_author_labels_20261210.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, COLS); w.writeheader()
    for r in arm:
        a = ans[r["id"]]
        w.writerow(dict(page_path=r["page_path"], layer_id=r["layer_id"], author_label=a["label"], comment=a.get("comment", ""), label_source="作者",
                        registration="q39", item_id=r["id"], copied_from_page="", author_class_v2=cls(a), name_population="背面処理の名前の外"))
print(out, hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
lab = {(r["page_path"], str(r["layer_id"])) for r in arm}
out2 = "outbox/q39_s1_guess_layers_20261210.csv"
with open(out2, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["page_path", "layer_id", "name", "page_frac", "pure_black", "base_white", "author_labelled"])
    for r in A: w.writerow([r["page_path"], r["layer_id"], r["name"], round(r["pf"], 4), round(r["pbs"], 3), round(r["bws"], 3), int((r["page_path"], str(r["layer_id"])) in lab)])
print(out2, len(A), hashlib.sha256(open(out2, "rb").read()).hexdigest()[:16])
