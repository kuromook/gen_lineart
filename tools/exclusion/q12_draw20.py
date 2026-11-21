"""Q12: 母集団(追補2)を印字し、AN × AF1 の頁のセルから各5頁を引く(種 20261122)。作者の答えは読まない。"""
import csv, random, hashlib
from collections import Counter, defaultdict
D = "data/census/"
for p in ("q12_pages_manga_illust_20261122.csv", "q_frame_likeness_layers_20261121.csv"): print(p, hashlib.sha256(open(D + p, "rb").read()).hexdigest()[:16])
pop = {r["page_path"]: r for r in csv.DictReader(open(D + "q12_pages_manga_illust_20261122.csv")) if r["in_q12"] == "1"}
print("母集団", len(pop), "頁 / 外した(作者の答えがイラスト)", sum(1 for r in csv.DictReader(open(D + "q12_pages_manga_illust_20261122.csv")) if r["in_q12"] != "1"))
f = lambda x: float(x) if x else 0
af1 = lambda r: f(r["long_axis_frac"]) + f(r["long_slant_frac"]) >= 0.6 and f(r["n_closed_k15"]) >= 2 and f(r["pure_black_frac"]) >= 0.9
L = defaultdict(list)
for r in csv.DictReader(open(D + "q_frame_likeness_layers_20261121.csv")):
    if r["set"] == "main" and r["page_path"] in pop: L[r["page_path"]].append(r)
cell = {}
for p in pop:
    an = any(r["cand_cls"] == "名前の候補(コマN・枠型)" for r in L[p]); a1 = any(af1(r) for r in L[p])
    cell[p] = f"AN{'+' if an else '-'}AF1{'+' if a1 else '-'}"
print("セル", dict(sorted(Counter(cell.values()).items())))
seen = {r["page_path"] for r in csv.DictReader(open("data/frames/check_pages_2019_2021_20261121.csv"))}
rnd = random.Random(20261122); picked = []; used_w = Counter()
order = ["AN+AF1+", "AN+AF1-", "AN-AF1+", "AN-AF1-"]
def take(c, k):
    ps = sorted(p for p in pop if cell[p] == c and p not in seen and p not in picked); rnd.shuffle(ps)
    ps.sort(key=lambda p: used_w[pop[p]["work_dir"]])  # 作品フォルダーが重ならない頁を先に(安定ソート)
    out = ps[:k]
    for p in out: used_w[pop[p]["work_dir"]] += 1
    return out
short = 0
for c in order[:3]:
    got = take(c, 5); short += 5 - len(got); picked += got
picked += take("AN-AF1-", 5 + short)
w = csv.writer(open("data/frames/q12_draw20_20261122.csv", "w")); w.writerow(["n", "cell", "page_path", "year_label", "work_dir", "has_line_layer_with_px", "table_status", "answer", "n_raster_layers"])
for i, p in enumerate(picked, 1):
    r = pop[p]; w.writerow([i, cell[p], p, r["year_label"], r["work_dir"], r["has_line_layer_with_px"], r["table_status"], r["answer"], len(L[p])])
print("引いた", len(picked), Counter(cell[p] for p in picked), "/ 作品フォルダー", len({pop[p]['work_dir'] for p in picked}))
print("名前の候補だけで入った頁(清書の層なし)を引いた数:", sum(1 for p in picked if pop[p]["has_line_layer_with_px"] != "1"))
print("札:", dict(sorted(Counter(pop[p]["year_label"] for p in picked).items())), "/ raster 層の数の和", sum(len(L[p]) for p in picked))
