# -*- coding: utf-8 -*-
"""R3 段1(試し10頁)の記録。**見た後**: 段1 の答えを見て腕を設計するので、ここの点は判定に使わない(登録)。

腕: B0 = 対 v6 の line_ids / sketch_ids、B1 = name_rule(下絵 → 下絵、清書 → 線画)。候補の層の中で比べる。
B0 の id のうち候補でない層は数えて印字する(規律9)。分からない は外して数える。
入力: data/census/r3_stage1_20261130/(層の表 v2・答え)。鍵(層 a/b)はここで初めて開き、層ごとに印字する
使い方: ./venv/bin/python tools/r3/score_stage1.py
"""
import collections, csv, hashlib, io, json

V = "data/census/r3_stage1_20261130"
LAYERS = V + "/r3_stage1_layers_v2_20261130.csv"
ANS = V + "/r3_answers.jsonl"
KEY = V + "/r3_stage1_pages_key_20261130.csv"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def main():
    print("層の表 %s / 答え %s / 鍵 %s" % (sha(LAYERS), sha(ANS), sha(KEY)))
    rows = list(csv.DictReader(io.open(LAYERS, encoding="utf-8")))
    key = {r["page_id"]: r["stratum"] for r in csv.DictReader(io.open(KEY, encoding="utf-8"))}
    last = {}
    for l in open(ANS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            last[r["item_id"]] = r
    pages = sorted({r["page_id"] for r in rows})
    outside = collections.Counter()
    tot = {arm: collections.Counter() for arm in ("B0", "B1")}
    pm = {arm: collections.Counter() for arm in ("B0", "B1")}
    for pid in pages:
        L = [r for r in rows if r["page_id"] == pid]
        for r in L:
            if r["candidate"] != "1":
                if r["in_v6_line_ids"] == "1":
                    outside["B0 線画の id が候補の外(%s)" % r["not_candidate_reason"]] += 1
                if r["in_v6_sketch_ids"] == "1":
                    outside["B0 下絵の id が候補の外(%s)" % r["not_candidate_reason"]] += 1
        C = [r for r in L if r["candidate"] == "1"]
        au = {}
        for r in C:
            v = last["%s:L%s" % (pid, r["layer_id"])]["value"]
            if v == "__unknown__":
                outside["分からない(外す)"] += 1
                continue
            au[r["layer_id"]] = {"sketch": "下絵", "line": "線画"}.get(v, "なし")
        arms = {
            "B0": {r["layer_id"]: ("線画" if r["in_v6_line_ids"] == "1" else "下絵" if r["in_v6_sketch_ids"] == "1" else "なし") for r in C},
            "B1": {r["layer_id"]: {"下絵": "下絵", "清書": "線画"}.get(r["name_rule"], "なし") for r in C},
        }
        hid = {r["layer_id"]: not (r["self_shown"] == "1" and r["ancestors_shown"] == "1") for r in C}
        aS = {k for k, v in au.items() if v == "下絵"}
        aL = {k for k, v in au.items() if v == "線画"}
        line = "%s(層 %s)候補 %d / 作者 下絵 %d(うち非表示 %d)・線画 %d" % (pid, key[pid], len(C), len(aS), sum(hid[k] for k in aS), len(aL))
        for arm, pr in arms.items():
            pS = {k for k in au if pr[k] == "下絵"}
            pL = {k for k in au if pr[k] == "線画"}
            okS, okL = pS == aS, pL == aL
            pm[arm]["下絵の集合が一致"] += okS
            pm[arm]["線画の集合が一致"] += okL
            pm[arm]["両方一致"] += okS and okL
            for role, P, A in (("下絵", pS, aS), ("線画", pL, aL)):
                tot[arm][role + " 当たり"] += len(P & A)
                tot[arm][role + " 予測"] += len(P)
                tot[arm][role + " 作者"] += len(A)
            line += " | %s 下絵 %d/%d 線画 %d/%d%s" % (arm, len(pS & aS), len(aS), len(pL & aL), len(aL), "" if okS and okL else " ×")
        print(line)
    print("\n外した・数えた(理由別):")
    for k, v in sorted(outside.items()):
        print("  %4d  %s" % (v, k))
    print("\n頁ごとの集合の一致(10頁。見た後、判定に使わない):")
    for arm in ("B0", "B1"):
        print("  %s  下絵 %d / 線画 %d / 両方 %d" % (arm, pm[arm]["下絵の集合が一致"], pm[arm]["線画の集合が一致"], pm[arm]["両方一致"]))
    print("\n層ごとの的中 / 取りこぼし:")
    for arm in ("B0", "B1"):
        for role in ("下絵", "線画"):
            t = tot[arm]
            h, p, a = t[role + " 当たり"], t[role + " 予測"], t[role + " 作者"]
            prec = "%.4f" % (h / p) if p else "判定保留(母数0)"
            miss = "%.4f" % (1 - h / a) if a else "判定保留(母数0)"
            print("  %s %s 的中 %s(%d/%d)/ 取りこぼし %s(作者 %d)" % (arm, role, prec, h, p, miss, a))


if __name__ == "__main__":
    main()
