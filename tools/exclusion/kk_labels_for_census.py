"""Q36〜Q38 の作者の答えを census の札の表(Q35 と同じ列)に並べる。最新の答えを取る。器具の出力は data/ 配下。"""
import json, csv, glob, collections, hashlib
OUT = "data/q35/kk_author_labels_q36_q38_20261209.csv"
COLS = ["page_path", "layer_id", "author_label", "comment", "label_source", "registration", "item_id", "copied_from_page", "author_class_v2", "name_population"]
rows = []
for q in ["q36", "q37", "q38"]:
    D = f"data/frames/{q}_hearing/"
    ans = {}
    for l in open(glob.glob(D + "*_answers.jsonl")[0]): a = json.loads(l); ans[a["item_id"]] = a
    arm = json.load(open(D + "arm_log.json"))
    miss = [r["id"] for r in arm if r["id"] not in ans]
    print(q, "表", len(arm), "答え", len(ans), "答えの無い行", miss)
    for r in arm:
        a = ans[r["id"]]
        rows.append(dict(page_path=r["page_path"], layer_id=str(r["layer_id"]), author_label=a["label"], comment=a.get("comment", ""),
                         label_source="作者", registration=q, item_id=r["id"], copied_from_page="", author_class_v2=a["label"], name_population="名前の外"))
keys = collections.Counter((r["page_path"], r["layer_id"]) for r in rows)
dup = [k for k, n in keys.items() if n > 1]
q35 = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/census/q35_author_labels_20261207.csv"))}
print("行", len(rows), "鍵の重複", len(dup), dup, "Q35 の表と重なる鍵", len(q35 & set(keys)))
for q in ["q36", "q37", "q38"]: print(q, dict(collections.Counter(r["author_label"] for r in rows if r["registration"] == q)))
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
print(OUT, "sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16])
# 写しの組: 札のある頁のうち、遅い方の写しを持つもの
cp = list(csv.DictReader(open("data/census/page_file_copies_20261123.csv")))
grp = {r["page_path"]: r["copy_group"] for r in cp}
members = collections.defaultdict(list)
for r in cp:
    if r["copy_group"]: members[r["copy_group"]].append(r)
allkeys = set(keys) | q35
pages = {p for p, _ in allkeys}
n_lay = collections.Counter()
for p in pages:
    g = grp.get(p, "")
    if not g: continue
    early = [m for m in members[g] if m["earliest_in_group"] == "1"]
    late = [m for m in members[g] if m["earliest_in_group"] == "0"]
    me = [m for m in members[g] if m["page_path"] == p][0]
    n_lay["頁(写しの組あり)"] += 1
    if me["earliest_in_group"] != "1": n_lay["札の頁が遅い方(想定外)"] += 1
    n_lay["遅い方の写しの頁"] += len(late)
    n_lay["写す層(札×遅い方)"] += sum(1 for k in allkeys if k[0] == p) * len(late)
print("札の頁", len(pages), "写し:", dict(n_lay))
