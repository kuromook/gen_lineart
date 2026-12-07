"""Q37: IC2・30行(N 24(新 6)/ X 6)。Q35 の列は q35_draw.py の読み込みを共有。出力 data/q35/q37_draw30_20261208.csv"""
import csv, collections, random, re, json
exec(open("tools/exclusion/q35_draw.py").read().split("# 20行")[0].replace("print(", "(lambda *a, **k: None)("))
import duckdb
con = duckdb.connect("/home/sh1/deepl/census_db/manuscripts.duckdb", read_only=True)
def name(k):
    r = con.execute("select name from layers where page_path=? and layer_id=?", [k[0], int(k[1])]).fetchone()
    return r[0] if r else ""
NM = lambda n: bool(re.match(r"^(縦|横)", n or "") or "消し" in (n or "") or "keshi" in (n or "").lower())
frac = {k: body[k]["nd"] / int(gs[k]["canvas_px"]) for k in body}
K2 = lambda k: k in body and body[k]["KS"] and frac[k] < .02

print("## IC2(Q35・Q36 の作者の答え、見た後)")
c = collections.Counter()
for f in ["data/census/q35_author_labels_20261207.csv"]:
    for r in csv.DictReader(open(f)): c[(r["author_label"] == "黒消し", NM(name((r["page_path"], r["layer_id"]))))] += 1
ans = {}
for l in open("data/frames/q36_hearing/q36_kuro_keshi_small_20261208_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
for r in json.load(open("data/frames/q36_hearing/arm_log.json")):
    c[(ans[r["id"]]["label"] == "黒消し", NM(name((r["page_path"], str(r["layer_id"])))))] += 1
print("  黒消し × NM 1", c[(True, True)], "/ 黒消し × NM 0", c[(True, False)], "/ 黒消しでない × NM 1", c[(False, True)], "/ 黒消しでない × NM 0", c[(False, False)])

pop = [r for r in csv.DictReader(open("data/q35/q37_population_20261208.csv"))]
wk = lambda pp: "\\".join(pp.split("\\")[:4])
rnd = random.Random(20261208); used = collections.Counter()
def pick(c, n, caps=(1, 2, 3)):
    c = sorted(c, key=lambda r: (r["page_path"], r["layer_id"])); rnd.shuffle(c); out = []
    for lim in caps:
        for r in c:
            if len(out) >= n: break
            if r in out or used[wk(r["page_path"])] >= lim or r["page_path"] in {x["page_path"] for x in out}: continue
            out.append(r); used[wk(r["page_path"])] += 1
    return out
N = pick([r for r in pop if r["year"] >= "2020"], 6, caps=(1, 2))
old = [r for r in pop if r["year"] < "2020"]
# 名前を散らす: 名前の種類ごとに順に1つずつ
kinds = ["横短", "縦", "横", "縦短", "二本消し", "三本消し"]
bykind = {k: [r for r in old if re.sub(r"[\s\d]+$", "", r["layer_name"]) == k] for k in kinds}
rest = [r for r in old if not any(r in v for v in bykind.values())]
print("旧の名前ごとの母集団", {k: len(v) for k, v in bykind.items()}, "その他の名前", len(rest), collections.Counter(r["layer_name"] for r in rest).most_common(5))
for k in kinds: N += pick(bykind[k], 1)
N += pick(old, 24 - len(N))
asked = {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q35/q35_draw20_20261206.csv"))} | {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open("data/q35/q36_draw30_20261207.csv"))}
xc = [k for k in body if K2(k) and body[k]["group"] == "その他" and k not in asked]
xc = [dict(page_path=k[0], layer_id=k[1], layer_name=name(k), year=year(k[0])) for k in xc]
xc = [r for r in xc if not NM(r["layer_name"])]
print("X の母集団", len(xc), "作品", len({wk(r["page_path"]) for r in xc}))
X = pick(xc, 6)
rows = [("N", r) for r in N] + [("X", r) for r in X]
print(f"\n## 30行: N {len(N)}(新 {sum(r['year'] >= '2020' for r in N)})/ X {len(X)} / 作品 {len({wk(r['page_path']) for _, r in rows})} / 頁 {len({r['page_path'] for _, r in rows})}")
with open("data/q35/q37_draw30_20261208.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "group", "page_path", "layer_id", "layer_name", "year", "work", "NM", "K2", "page_frac", "pure_black"])
    for i, (g, r) in enumerate(rows, 1):
        k = (r["page_path"], r["layer_id"]); k2 = (int(bool(K2(k))) if k in body else "列なし")
        w.writerow([i, g, r["page_path"], r["layer_id"], r["layer_name"], r["year"], r["page_path"].split("\\")[3], int(NM(r["layer_name"])), k2, round(frac[k], 5) if k in body else "", body[k]["pb"] if k in body else ""])
        print(f"  {i:2d} {g} {r['year']:6s} {r['layer_name'][:6]:6s} K2 {k2} 頁比 {round(frac[k], 4) if k in body else '-'}")
