"""Q28: 聞く層を引く。候補2頁(画は census へ発注)+ 候補でない18層(Q22 の未見頁から札ごと)"""
import csv, json, random, collections
D = "data/census/"
L = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(D + "q_frame_likeness_layers_20261121.csv")) if r["set"] == "main"}
pop = {r["q"]: r for r in csv.DictReader(open("data/frames/q22_pop_20261124.csv"))}
log = {r["q"]: r for r in json.load(open("data/frames/q22_run/arm_log.json"))}
first = {}
for q in sorted(log): first.setdefault(log[q]["layer_md5"], q)
heard = {json.loads(l)["item_id"] for l in open("data/frames/q22_hearing/q22_panel_guess_r2_broaden_20261124_answers.jsonl")}
heard |= {json.loads(l)["item_id"].rsplit("_", 1)[0] for s in ("s1", "s2") for l in open(f"data/frames/q27_hearing/q27_panel_guess_unseen_20261124_{s}_answers.jsonl")}
un = [q for q in sorted(log) if first[log[q]["layer_md5"]] == q and q not in heard]
def cand(q):
    r = L[(pop[q]["page_path"], pop[q]["layer_id"])]; return float(r["pure_black_frac"]) < 0.5 or float(r["n_cc"]) >= 20
neg = [q for q in un if not cand(q)]
print("Q22 の未見(Q22・Q27 で聞いた頁を除く)", len(un), "/ 候補", len(un) - len(neg), "/ 候補でない", len(neg))
by = collections.defaultdict(list)
for q in neg: by[pop[q]["year_label"]].append(q)
quota = {y: max(1, round(18 * len(v) / len(neg))) for y, v in by.items()}
while sum(quota.values()) > 18: quota[max(quota, key=lambda y: quota[y])] -= 1
while sum(quota.values()) < 18: quota[max(by, key=lambda y: len(by[y]) - quota[y])] += 1
rnd = random.Random(20261124); pick = []
for y in sorted(by): ps = by[y][:]; rnd.shuffle(ps); pick += ps[:quota[y]]
print("札ごと", {y: (len(by[y]), quota[y]) for y in sorted(by)})
json.dump(sorted(pick), open("data/frames/q28_negatives_20261124.json", "w"))
with open("outbox/q28_mixed_candidates_images_order_20261124.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "page_path", "layer_id", "rank_above_paper"])
    for q, p, ls in (("q28_01", r"F:\manuscripts\2022b\hyoui_color\hyoui\page0043.clip", ["214", "215"]), ("q28_02", r"F:\manuscripts\2024\ako3B\ako3B\page0027.clip", ["38"])):
        w.writerow([q, "page", p, "", ""])
        for l in ls: w.writerow([q, "layer", p, l, L[(p, l)]["rank_above_paper"]])
print("引いた", sorted(pick))
