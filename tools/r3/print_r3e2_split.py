# -*- coding: utf-8 -*-
"""R3e 第2段の印字(登録 config/prereg_r3e2_pen_split_20261206.md)。走らせる前に commit する。**棒なし・判定なし**(正解ラベル作り)。
答え: R3d 便1・便2 → R3e 聞き直し → 第2段(line / add / beta / __unknown__)の順に重ねた、層ごとの最後の答え
集合(両方、名前を付けて):
  線画(狭)          = 第2段 line
  線画(狭+書き足し) = 第2段 line ∪ add
外す層(理由別に印字): どの段でも「分からない」と答えた層
凍らせた規則 R・B0 の線画の予測と、各集合がそろう頁の数(見るだけ)
出力: data/census/r3d_20261205/r3e2_split_print_20261207.txt
使い方: ./venv/bin/python tools/r3/print_r3e2_split.py | tee data/census/r3d_20261205/r3e2_split_print_20261207.txt
"""
import collections, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import sha
from score_r3e_pen import load, V

SPL = V + "/r3e2_split_answers.jsonl"
SPL_SHA = "dfa1d900a83f53929fccaf26dafffa0bfd93a3bcd9510223dffce52938a1aedb"  # 250層そろった時点(12-07 20:28)
NAME = {"line": "線画", "add": "書き足し", "beta": "ベタ", "__unknown__": "分からない"}


def main():
    rule, fl, last, reh = load()
    assert sha(SPL) == SPL_SHA, "第2段の答えの sha がちがう"
    spl, cm = {}, {}
    for l in open(SPL, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            assert r["interview_id"] == "r3e2_split_20261206"
            spl[r["item_id"]] = r["value"]
            if r.get("comment", "").strip():
                cm[r["item_id"]] = r["comment"]
    print("第2段の答え %d 層: %s" % (len(spl), {NAME[k]: v for k, v in collections.Counter(spl.values()).items()}))
    print("一言(混ざっている など):", cm or "なし")

    L, drop = [], collections.Counter()
    for (pid, lid), r in sorted(rule.items()):
        k = "%s:L%s" % (pid, lid)
        v, w, s = last[k], reh.get(k), spl.get(k)
        if v == "__unknown__":
            drop["R3d で分からない"] += 1
            continue
        if w == "__unknown__":
            drop["聞き直しで分からない"] += 1
            continue
        if s == "__unknown__":
            drop["第2段で分からない"] += 1
            continue
        pen = v == "line" or w == "pen"
        assert pen == (s is not None), ("ペン入れと第2段の範囲が合わない", k)
        L.append(dict(page=pid, lid=lid, R=r["R"], B0=r["B0"], s=s, src="聞き直し" if w == "pen" else ("R3d 線画" if pen else "")))
    print("数えた層 %d / 外した(理由別): %s" % (len(L), dict(drop)))

    sets = {"線画(狭)": ("line",), "線画(狭+書き足し)": ("line", "add")}
    by = collections.defaultdict(list)
    for o in L:
        by[o["page"]].append(o)
    print("\n## 頁ごと(層の数)")
    print("  頁      層  ペン入れ  線画  書き足し  ベタ / R 線画 / そろう R: 狭・狭+書き足し / B0: 狭・狭+書き足し")
    agree = collections.Counter()
    for pid in sorted(by):
        P = by[pid]
        R = {o["lid"] for o in P if o["R"] == "線画"}
        B = {o["lid"] for o in P if o["B0"] == "線画"}
        c = collections.Counter(o["s"] for o in P if o["s"])
        mk = []
        for nm, vs in sets.items():
            A = {o["lid"] for o in P if o["s"] in vs}
            agree[("R", nm)] += A == R
            agree[("B0", nm)] += A == B
            mk.append(("○" if A == R else "×", "○" if A == B else "×"))
        print("  %s %4d %6d %8d %6d %8d %6d / R %s・%s / B0 %s・%s" % (
            pid, len(P), sum(c.values()), c["line"], c["add"], c["beta"], len(R), mk[0][0], mk[1][0], mk[0][1], mk[1][1]))
    print("\n## 凍らせた規則の線画の予測と集合がそろう頁(見るだけ。棒ではない)/ %d 頁" % len(by))
    for nm in sets:
        print("  %s: R %d・B0 %d" % (nm, agree[("R", nm)], agree[("B0", nm)]))
    for nm, vs in sets.items():
        e = [o for o in L if (o["R"] == "線画") != (o["s"] in vs)]
        print("  %s に対する R の誤り %d(言いすぎ %d・取りこぼし %d)。言いすぎの内訳(第2段の答え): %s" % (
            nm, len(e), sum(o["R"] == "線画" for o in e), sum(o["R"] != "線画" for o in e),
            {NAME.get(k, "ペン入れでない"): v for k, v in collections.Counter(o["s"] for o in e if o["R"] == "線画").items()}))
    print("\n## 出どころ別の内訳(第2段の答え)")
    for src in ("R3d 線画", "聞き直し"):
        G = [o for o in L if o["src"] == src]
        print("  %s %d 層: %s" % (src, len(G), {NAME[k]: v for k, v in collections.Counter(o["s"] for o in G).items()}))
    print("  R が線画と言った層の第2段の答え: %s" % {NAME[k]: v for k, v in collections.Counter(o["s"] for o in L if o["R"] == "線画" and o["s"]).items()})


if __name__ == "__main__":
    main()
