"""Q51 規則3 を広げる案の聞き取り(登録 doc/q51_cpg_kk_rule3_extension_hearing_registration_20261219.md)。
census の一覧 32層(sha 9695cba3…)を頁ごとに2便へ分ける(頁の順を種 20261228 で混ぜ、層の数が 16 を超えない限り便1へ、残りを便2へ)。
同じ頁の層は同じ便に入れて頁の中は index の順。出力 data/cpg/q51_s<N>_layers_20261219.csv / 画の一覧 outbox/q51_s<N>_images_order_20261219.csv"""
import csv, collections, hashlib, random
F = "data/cpg/kk_rule3_hearing_candidates_20261219.csv"
assert hashlib.sha256(open(F, "rb").read()).hexdigest().startswith("9695cba3e85556141e981e43fd1620fc"), "一覧の sha が違う"
C = list(csv.DictReader(open(F, encoding="utf-8")))
pg = collections.defaultdict(list)
for c in C: pg[c["cpg_path"]].append(c)
pages = sorted(pg); random.Random(20261228).shuffle(pages)
S = {1: [], 2: []}
for p in pages:
    L = sorted(pg[p], key=lambda x: int(x["index"]))
    (S[1] if len(S[1]) + len(L) <= 16 else S[2]).extend(L)
for s, out in S.items():
    print(f"便 s{s}: 層 {len(out)} / 頁 {len({x['cpg_path'] for x in out})} / 形 {dict(collections.Counter(x['candidate'] for x in out))} / 年 {sorted(collections.Counter(x['year_label'] for x in out).items())}")
    fn = f"data/cpg/q51_s{s}_layers_20261219.csv"
    with open(fn, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["row"] + list(out[0])); w.writeheader(); [w.writerow(dict(row=i, **x)) for i, x in enumerate(out, 1)]
    fo = f"outbox/q51_s{s}_images_order_20261219.csv"
    with open(fo, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["q", "kind", "cpg_path", "index", "file", "ground"]); seen = set()
        for i, x in enumerate(out, 1):
            if x["cpg_path"] not in seen: w.writerow([f"q51s{s}_p{len(seen)+1:02d}", "page", x["cpg_path"], "", "", "white"]); seen.add(x["cpg_path"])
            w.writerow([f"q51s{s}_{i:02d}", "layer", x["cpg_path"], x["index"], x["file"], "grey128"])
    print(fo, "行", sum(1 for _ in open(fo)) - 1, hashlib.sha256(open(fo, "rb").read()).hexdigest())
