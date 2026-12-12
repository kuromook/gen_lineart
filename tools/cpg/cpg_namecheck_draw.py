""".cpg 名前の裁定の目視の便(ユーザーの承認 12-12 の 24層の案から、黒消しの 12層は Q45 へ移した残り 12層)。
背面処理の品番(完全一致)4 / フォルダー 背面処理 直下の `背景`(.cra)4 / フォルダー 描き文字 直下の `黒文字`・`白文字`(.cra 読めた)4。1作品1行、種 20261217。
年をまたいだ写しの見込み(相対パス・index・画素が同じ遅い方)は除く。一覧 outbox/cpg_namecheck12_images_order_20261212.csv"""
import csv, random, collections, hashlib
R = list(csv.DictReader(open("../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")))
BT = {"おどろ1114", "おどろ1136", "おどろ1135", "おどろ515", "おどろ513", "マーブル DE361", "トローン1024"}
F = lambda n: {(r["cpg_path"], r["index"]) for r in R if r["name"] == n and r["ext"] == ".clf"}
fb, fk = F("背面処理"), F("描き文字")
seen = {}; dup = set()
for r in sorted(R, key=lambda r: r["cpg_path"].split("\\")[2]):
    k = ("\\".join(r["cpg_path"].split("\\")[3:]), r["index"], r["n_px"])
    if k in seen: dup.add((r["cpg_path"], r["index"]))
    else: seen[k] = 1
ok = lambda r: r["ext"] == ".cra" and r["cra_status"] == "読めた" and int(r["n_px"] or 0) >= 2000 and (r["cpg_path"], r["index"]) not in dup
G = {"bt_name": [r for r in R if r["name"] in BT and ok(r)],
     "bt_folder_haikei": [r for r in R if r["name"] == "背景" and (r["cpg_path"], r["parent_index"]) in fb and ok(r)],
     "km_folder_moji": [r for r in R if r["name"] in ("黒文字", "白文字") and (r["cpg_path"], r["parent_index"]) in fk and ok(r)]}
rng = random.Random(20261217); out = []; pw = collections.Counter()
for g, C in G.items():
    C = sorted(C, key=lambda r: (r["cpg_path"], r["index"])); rng.shuffle(C); got = 0
    print(g, "候補", len(C), "作品", len({r['cpg_path'].split(chr(92))[3] for r in C}))
    for r in C:
        w = r["cpg_path"].split("\\")[3]
        if got >= 4 or pw[w] >= 1: continue
        pw[w] += 1; got += 1; out.append(dict(group=g, cpg_path=r["cpg_path"], index=r["index"], file=r["file"], name=r["name"], n_px=r["n_px"]))
print("写しの見込みで除いた層(全体)", len(dup))
for i, r in enumerate(out, 1): r["q"] = f"cn_{i:02d}"
fn = "data/cpg/cpg_namecheck12_draw_20261212.csv"
with open(fn, "w", newline="") as f: w = csv.DictWriter(f, ["q", "group", "cpg_path", "index", "file", "name", "n_px"]); w.writeheader(); w.writerows(out)
o2 = "outbox/cpg_namecheck12_images_order_20261212.csv"
with open(o2, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index"])
    for r in out: w.writerow([r["q"], "page", r["cpg_path"], ""]); w.writerow([r["q"], "layer", r["cpg_path"], r["index"]])
print(len(out), "行 / 一覧", o2, hashlib.sha256(open(o2, "rb").read()).hexdigest()[:16], dict(collections.Counter(r["group"] for r in out)))
print("年", sorted(collections.Counter(r["cpg_path"].split("\\")[2] for r in out).items()))
