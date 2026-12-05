# -*- coding: utf-8 -*-
"""R3d の採点(登録 config/prereg_r3d_rule_then_stat_check_20261205.md)。走らせる前に commit する。
凍らせた表の sha256 を確かめ、帰無値(印の割合)を先に印字してから F1(主・層・線画)・F2(頁、棒なし)・印字だけの表。
答え: 便1・便2 の最後の答え。sketch → 下絵 / line → 線画 / __none__・other_sketch → なし(別の頁・版の下絵は集合に入れない)
  __unknown__ は外して数える(理由別に印字)
出力: data/census/r3d_20261205/r3d_score_20261205.txt(標準出力と同じ)
使い方: ./venv/bin/python tools/r3/score_r3d.py | tee data/census/r3d_20261205/r3d_score_20261205.txt
"""
import collections, csv, io, json, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import sha

V = "data/census/r3d_20261205"
RULE = V + "/r3d_rule_frozen_20261205.csv"
FLAGS = V + "/r3d_flags_frozen_20261205.csv"
THR = V + "/r3d_flags_thresholds_20261205.json"
SHA = {RULE: "2a0b20b28d0c85d70981682e94934a986acc02d7eb0f0b3781025721275fd27a",
       FLAGS: "898a756b2b2c35646156b003780d6a761dd2bcd85aacff97144c648e086562d5",
       THR: "dc2545634b999dabb27ab622da146fd5bd826536ff48e76bf61730ec51b4618e"}
ANS = [(V + "/r3d_b1_answers.jsonl", "r3d_b1_20261205"), (V + "/r3d_b2_answers.jsonl", "r3d_b2_20261205")]
AJ = {"sketch": "下絵", "line": "線画", "__none__": "なし", "other_sketch": "なし"}
CAP = 0.20


def binom_sf(k, n, q):
    return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def main():
    for p, h in SHA.items():
        assert sha(p) == h, ("sha がちがう", p)
    print("凍らせた表の sha256: 3つとも登録と一致")
    rule = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(RULE, encoding="utf-8"))}
    fl = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(FLAGS, encoding="utf-8"))}
    assert set(rule) == set(fl) and all(rule[k]["R"] == fl[k]["R"] for k in rule)
    pages = {r["page_id"]: r for r in csv.DictReader(io.open(V + "/r3d_pages_20261205.csv", encoding="utf-8"))}
    key = {r["page_id"]: r["stratum"] for r in csv.DictReader(io.open(V + "/r3d_pages_key_20261205.csv", encoding="utf-8"))}
    last, raw = {}, collections.Counter()
    for path, iid in ANS:
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                assert r["interview_id"] == iid
                last[r["item_id"]] = r
    L = []
    drop = collections.Counter()
    for (pid, lid), r in sorted(rule.items()):
        v = last["%s:L%s" % (pid, lid)]["value"]
        raw[v] += 1
        if v == "__unknown__":
            drop["作者が「分からない」"] += 1
            continue
        if v not in AJ:
            drop["知らない答え " + v] += 1
            continue
        f = fl[(pid, lid)]
        L.append(dict(page=pid, lid=lid, R=r["R"], B0=r["B0"], a=AJ[v], raw=v,
                      flag=int(f["flag_line"]), S1=int(f["S1"]), S2=int(f["S2"]), S3=int(f["S3"]), S4=int(f["S4"]),
                      cmp=f["r_alpha"] != ""))
    print("頁 %d・層 %d・答えの内訳 %s" % (len(pages), len(rule), dict(raw)))
    for k, v in drop.items():
        print("  外した層(理由別):", k, v)
    print("  頁の問い(下絵のコマ):", dict(collections.Counter(last[p + ":panels"]["value"] for p in pages)))
    cm = [last[p + ":page"]["comment"] for p in pages if last.get(p + ":page", {}).get("comment", "").strip()]
    print("  頁の一言:", cm or "なし")

    # 帰無値を先に
    n_all = len(rule)
    nf = sum(int(f["flag_line"]) for f in fl.values())
    q = nf / n_all
    print("\n## 帰無値(先に印字)")
    print("印の割合 = %d / %d = %.4f。無作為に同じ割合の層に印を付けたとき、規則の線画の誤りのうち拾える割合の期待値 = %.4f" % (nf, n_all, q, q))

    # F1
    err = [o for o in L if (o["R"] == "線画") != (o["a"] == "線画")]
    over = [o for o in err if o["R"] == "線画"]
    miss = [o for o in err if o["R"] != "線画"]
    k = sum(o["flag"] for o in err)
    p = binom_sf(k, len(err), q) if err else float("nan")
    ok = bool(err) and k / len(err) > q and p < 0.05 and q <= CAP
    print("\n## F1(主・層・線画)")
    print("規則 R の線画の誤り %d 層(言いすぎ %d・取りこぼし %d)。印が付いた %d → 拾えた割合 %.4f 対 印の割合 %.4f" % (
        len(err), len(over), len(miss), k, k / len(err) if err else float("nan"), q))
    print("  言いすぎ: S1 が拾った %d / %d、取りこぼし: S2 が拾った %d / %d" % (
        sum(o["S1"] for o in over), len(over), sum(o["S2"] for o in miss), len(miss)))
    print("  片側二項 p = %.4g / 印の割合 ≤ 0.20: %s" % (p, q <= CAP))
    print("  **F1: %s**" % ("通る" if ok else "落ちる"))
    print("  比べられない層(頁に R の線画が無い)の誤り: %d(印は付かない)" % sum(not o["cmp"] for o in err))
    nf_ok = sum(o["flag"] for o in L if (o["R"] == "線画") == (o["a"] == "線画"))
    print("  印を付けたが規則が正しかった層: %d / 印 %d" % (nf_ok, sum(o["flag"] for o in L)))

    # F2
    print("\n## F2(頁、棒なし)線画の集合が作者とそろう頁")
    by = collections.defaultdict(list)
    for o in L:
        by[o["page"]].append(o)
    agree_r = agree_f = agree_b0 = 0
    sk_r = sk_b0 = 0
    rows = []
    for pid in sorted(pages):
        P = by[pid]
        A = {o["lid"] for o in P if o["a"] == "線画"}
        R = {o["lid"] for o in P if o["R"] == "線画"}
        F = {o["lid"] for o in P if (o["a"] == "線画" if o["flag"] else o["R"] == "線画")}
        B = {o["lid"] for o in P if o["B0"] == "線画"}
        As = {o["lid"] for o in P if o["a"] == "下絵"}
        Rs = {o["lid"] for o in P if o["R"] == "下絵"}
        Bs = {o["lid"] for o in P if o["B0"] == "下絵"}
        agree_r += A == R
        agree_f += A == F
        agree_b0 += A == B
        sk_r += As == Rs
        sk_b0 += As == Bs
        e = [o for o in P if (o["R"] == "線画") != (o["a"] == "線画")]
        rows.append("  %s %s %s 層 %3d 線画 作者 %3d R %3d 誤り %2d(印 %2d)印 %2d / 線画そろう R %s・印で直す %s / 下絵 作者 %d R %d B0 %d そろう R %s・B0 %s" % (
            pid, key[pid], pages[pid]["work_id"].split("_")[1], len(P), len(A), len(R), len(e), sum(o["flag"] for o in e),
            sum(o["flag"] for o in P), "○" if A == R else "×", "○" if A == F else "×", len(As), len(Rs), len(Bs),
            "○" if As == Rs else "×", "○" if As == Bs else "×"))
    print("規則だけ %d / %d 頁 → 印の付いた層だけ作者の答えに直すと %d / %d 頁(増えた %d)。印の割合 %.4f" % (
        agree_r, len(pages), agree_f, len(pages), agree_f - agree_r, q))
    print("\n## 印字だけ(棒なし)")
    print("線画の集合がそろう頁: R %d・B0 %d / 下絵の集合がそろう頁: R %d・B0 %d(17頁)" % (agree_r, agree_b0, sk_r, sk_b0))
    print("頁ごと:")
    print("\n".join(rows))
    serr = [o for o in L if (o["R"] == "下絵") != (o["a"] == "下絵")]
    print("下絵の誤り %d 層(言いすぎ %d・取りこぼし %d)。S3 が言いすぎを拾った %d・S4 が取りこぼしを拾った %d。S3 の印 %d・S4 の印 %d" % (
        len(serr), sum(o["R"] == "下絵" for o in serr), sum(o["R"] != "下絵" for o in serr),
        sum(o["S3"] for o in serr if o["R"] == "下絵"), sum(o["S4"] for o in serr if o["R"] != "下絵"),
        sum(o["S3"] for o in L), sum(o["S4"] for o in L)))
    print("層(s)(n)・年代札ごとの F1 の材料((n) は2頁だけ):")
    for name, f in (("層", lambda o: key[o["page"]]), ("年代札", lambda o: pages[o["page"]]["work_id"].split("_")[1])):
        g = collections.defaultdict(list)
        for o in L:
            g[f(o)].append(o)
        for kk in sorted(g):
            G = g[kk]
            e = [o for o in G if (o["R"] == "線画") != (o["a"] == "線画")]
            print("  %s %s: 層 %d・印 %d(%.3f)・線画の誤り %d・拾えた %d" % (
                name, kk, len(G), sum(o["flag"] for o in G), sum(o["flag"] for o in G) / len(G), len(e), sum(o["flag"] for o in e)))
    print("誤りの層(言いすぎ・取りこぼし)と印:")
    for o in err:
        f = fl[(o["page"], o["lid"])]
        print("  %s L%s R=%s 作者=%s 印=%s 比=(%s, %s, %s)" % (o["page"], o["lid"], o["R"], o["a"],
              ",".join(n for n in ("S1", "S2") if o[n]) or "なし", f["r_alpha"] or "—", f["r_colour"] or "—", f["r_width"] or "—"))


if __name__ == "__main__":
    main()
