# -*- coding: utf-8 -*-
"""R3f の採点(登録 config/prereg_r3f_beta_split_20261208.md)。走らせる前に commit する。
凍らせたもの: 規則 R・B0 の予測(r3f_rule_frozen、7頁)・印 β(r3f_marks_frozen、R3d の17頁で選んだ)。統計量は R3f の7頁の納品
答え: sketch → 下絵 / line → 線画 / add → 書き足し / beta → ベタ / __none__・other_sketch → なし / __unknown__ は外す(理由別)
頁の線画 = 線画(狭)= line だけ(ユーザー 12-07)。線画(狭+書き足し) は名前を付けて印字だけ
帰無値 b を先に印字 → F1(主・R−β): 外した n 層のうち線画(狭)でない k。k/n > max(0.5, b) かつ 片側二項 p < 0.05 で通る。n = 0 は判定保留
F2(R−β−γ): γ は凍らせなかった(交差検証で目的 0)→「腕を落とした」と印字
出力: data/census/r3f_20261208/r3f_score_20261209.txt
使い方: ./venv/bin/python tools/r3/score_r3f.py | tee data/census/r3f_20261208/r3f_score_20261209.txt
"""
import collections, csv, io, json, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import sha

V = "data/census/r3f_20261208"
RULE = V + "/r3f_rule_frozen_20261208.csv"
MARKS = V + "/r3f_marks_frozen_20261208.json"
ANS = V + "/r3f_answers.jsonl"
STATS = "data/census/r3f_layer_stats_20261208/r3f_layer_stats_20261208.csv"
SHA = {RULE: "4ce12fdd66cd6df043f7d8f1cef4bfd388f4089d55fd0a4f60358d345ca2a011",
       MARKS: "0f9c73b484ab8cbacc6df2e23d83a22e2974e00d8afac9118f7a3d730a779642",
       ANS: "2429923663ef8850e407eb0c1b62befc1b07555439226c0aef3a4649ccd7064a",  # 79層・7頁がそろった時点(12-09 05:05)
       STATS: "729c584fc9db631face8f6712dbfaa3665923a9e441942287788dd9f05738e22"}
AJ = {"sketch": "下絵", "line": "線画", "add": "書き足し", "beta": "ベタ", "__none__": "なし", "other_sketch": "なし"}


def binom_sf(k, n, q):
    return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def main():
    for p, h in SHA.items():
        assert sha(p) == h, ("sha がちがう", p)
    print("凍らせた規則・印・答え・統計量の sha256: 4つとも一致")
    mk = json.load(open(MARKS, encoding="utf-8"))["marks"]
    assert set(mk) == {"β"}, mk
    b = mk["β"]
    assert b["kind"] == "raw" and b["direction"] == ">"
    print("印 β: 素の %s > %.6g(R3d の17頁で凍らせた)/ γ: 凍らせていない" % (b["column"], b["threshold"]))
    rule = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(RULE, encoding="utf-8"))}
    st = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(STATS, encoding="utf-8"))}
    assert set(rule) == set(st), "規則と統計量の層がそろわない"
    pages = {r["page_id"]: r for r in csv.DictReader(io.open(V + "/r3f_pages_20261208.csv", encoding="utf-8"))}
    last = {}
    for l in open(ANS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            assert r["interview_id"] == "r3f_20261208"
            last[r["item_id"]] = r
    L, drop, raw = [], collections.Counter(), collections.Counter()
    for (pid, lid), r in sorted(rule.items()):
        v = last["%s:L%s" % (pid, lid)]["value"]
        raw[v] += 1
        if v == "__unknown__":
            drop["作者が「分からない」"] += 1
            continue
        if v not in AJ:
            drop["知らない答え " + v] += 1
            continue
        L.append(dict(page=pid, lid=lid, R=r["R"], B0=r["B0"], a=AJ[v], raw=v,
                      beta=float(st[(pid, lid)][b["column"]]) > b["threshold"], w=float(st[(pid, lid)][b["column"]])))
    print("頁 %d・層 %d・答えの内訳 %s" % (len(pages), len(rule), dict(raw)))
    print("  外した層(理由別):", dict(drop) or "なし")
    print("  頁の問い(下絵のコマ):", dict(collections.Counter(last[p + ":panels"]["value"] for p in pages)))
    cm = {k: r["comment"] for k, r in last.items() if r.get("comment", "").strip()}
    print("  一言:", cm or "なし")

    RL = [o for o in L if o["R"] == "線画"]
    nonline = [o for o in RL if o["a"] != "線画"]
    bq = len(nonline) / len(RL) if RL else float("nan")
    q = max(0.5, bq)
    print("\n## 帰無値(先に印字)")
    print("R の線画 %d 層のうち線画(狭)でない %d → b = %.4f(内訳 %s)。棒の帰無 = max(0.5, b) = %.4f" % (
        len(RL), len(nonline), bq, dict(collections.Counter(o["a"] for o in nonline)), q))

    print("\n## F1(主・R−β)")
    F = [o for o in RL if o["beta"]]
    n, k = len(F), sum(o["a"] != "線画" for o in F)
    if n == 0:
        print("β が外した層 0 → **F1: 判定保留(β が1層も外さなかった)**")
    else:
        p = binom_sf(k, n, q)
        ok = k / n > q and p < 0.05
        print("β が外した %d 層のうち線画(狭)でない %d → %.4f 対 %.4f、片側二項 p = %.4g" % (n, k, k / n, q, p))
        print("  外した層の答え: %s" % dict(collections.Counter(o["a"] for o in F)))
        print("  **F1: %s**" % ("通る" if ok else "落ちる(棒に届かない)"))
        print("  参考(棒ではない): 帰無 b = %.4f だけに対する片側二項 p = %.4g" % (bq, binom_sf(k, n, bq)))
    print("\n## F2(従・R−β−γ)\n**腕を落とした**(γ は R3d の交差検証で目的 0、凍らせていない)。判定しない")

    print("\n## 印字だけ(棒なし)")
    by = collections.defaultdict(list)
    for o in L:
        by[o["page"]].append(o)
    for nm, inc in (("線画(狭)", ("線画",)), ("線画(狭+書き足し)【名前付き・頁の線画の定義ではない】", ("線画", "書き足し"))):
        ag = collections.Counter()
        for P in by.values():
            A = {o["lid"] for o in P if o["a"] in inc}
            ag["R"] += A == {o["lid"] for o in P if o["R"] == "線画"}
            ag["R−β"] += A == {o["lid"] for o in P if o["R"] == "線画" and not o["beta"]}
            ag["B0"] += A == {o["lid"] for o in P if o["B0"] == "線画"}
        e = [o for o in L if (o["R"] == "線画") != (o["a"] in inc)]
        e2 = [o for o in L if (o["R"] == "線画" and not o["beta"]) != (o["a"] in inc)]
        print("%s: 集合がそろう頁 R %d・R−β %d・B0 %d / %d。R の誤り %d(言いすぎ %d・取りこぼし %d)→ R−β %d" % (
            nm, ag["R"], ag["R−β"], ag["B0"], len(by), len(e), sum(o["R"] == "線画" for o in e),
            sum(o["R"] != "線画" for o in e), len(e2)))
    sk = sum({o["lid"] for o in P if o["a"] == "下絵"} == {o["lid"] for o in P if o["R"] == "下絵"} for P in by.values())
    print("下絵の集合がそろう頁: R %d / %d" % (sk, len(by)))
    print("頁ごと(層(s) だけ。(n) は 0頁):")
    for pid in sorted(by):
        P = by[pid]
        A = {o["lid"] for o in P if o["a"] == "線画"}
        R = {o["lid"] for o in P if o["R"] == "線画"}
        Rb = {o["lid"] for o in P if o["R"] == "線画" and not o["beta"]}
        c = collections.Counter(o["a"] for o in P)
        print("  %s %s 層 %2d 線画 %d・書き足し %d・ベタ %d・下絵 %d / R 線画 %d・β %d / そろう R %s・R−β %s" % (
            pid, pages[pid]["work_id"].split("_")[1], len(P), c["線画"], c["書き足し"], c["ベタ"], c["下絵"], len(R),
            sum(o["beta"] for o in P if o["R"] == "線画"), "○" if A == R else "×", "○" if A == Rb else "×"))
    print("R の線画の層と β(太さの中央値):")
    for o in RL:
        if o["beta"] or o["a"] != "線画":
            print("  %s L%s 作者=%s width_median=%.3f β=%s" % (o["page"], o["lid"], o["a"], o["w"], "印" if o["beta"] else "—"))
    print("R の取りこぼし(作者 線画・R 線画でない):", [(o["page"], o["lid"], o["R"]) for o in L if o["a"] == "線画" and o["R"] != "線画"])


if __name__ == "__main__":
    main()
