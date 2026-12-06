# -*- coding: utf-8 -*-
"""R3e 第1段の数え直し(登録 config/prereg_r3e_pen_ire_20261206.md)。走らせる前に commit する。**新しい判定はしない**。
凍らせた R3d の表(規則 R・B0・印・しきい値)をそのまま使い、元の定義の値と「ペン入れの定義での値」を並べて印字する。
答え:
  元の定義   : R3d 便1・便2 の最後の答え(score_r3d.py と同じ。line → 線画、sketch → 下絵、__none__・other_sketch → なし)
  ペン入れ   : 元の line、または聞き直し(r3e_rehear)で pen → ペン入れ。聞き直しで __none__ → なし。聞き直しの __unknown__ は外す
  どちらも元の __unknown__ は外す(理由別に印字)
F1 と同じ式はペン入れの側では **棒ではない**(印のしきい値は元の定義の答えで選んだ)
出力: data/census/r3d_20261205/r3e_pen_recount_20261206.txt
使い方: ./venv/bin/python tools/r3/score_r3e_pen.py | tee data/census/r3d_20261205/r3e_pen_recount_20261206.txt
"""
import collections, csv, io, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import sha
from score_r3d import SHA, RULE, FLAGS, ANS, V, binom_sf

REH = V + "/r3e_rehear_answers.jsonl"
REH_SHA = "a09fe5dee08e67f06aa457c3124943e6fbe463c8cab46753b333540d440fbe40"  # 225層そろった時点(12-06 22:33)
OLD = {"sketch": "下絵", "line": "線画", "__none__": "なし", "other_sketch": "なし"}


def load():
    for p, h in list(SHA.items()) + [(REH, REH_SHA)]:
        assert sha(p) == h, ("sha がちがう", p)
    print("凍らせた表 3つと聞き直しの答えの sha256: 登録・器具の値と一致")
    rule = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(RULE, encoding="utf-8"))}
    fl = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(FLAGS, encoding="utf-8"))}
    last = {}
    for path, iid in ANS:
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                assert r["interview_id"] == iid
                last[r["item_id"]] = r["value"]
    reh = {}
    for l in open(REH, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            assert r["interview_id"] == "r3e_rehear_20261206"
            reh[r["item_id"]] = r["value"]
    asked = {i for i, v in last.items() if v == "__none__" and ":L" in i}
    assert set(reh) == asked, ("聞き直しの範囲が「どちらでもない」の層と合わない", len(reh), len(asked))
    return rule, fl, last, reh


def build(rule, fl, last, reh, pen):
    L, drop = [], collections.Counter()
    for (pid, lid), r in sorted(rule.items()):
        k = "%s:L%s" % (pid, lid)
        v = last[k]
        if v == "__unknown__":
            drop["元の答えが「分からない」"] += 1
            continue
        a = OLD[v]
        if pen and v == "__none__":
            w = reh[k]
            if w == "__unknown__":
                drop["聞き直しで「分からない」"] += 1
                continue
            a = {"pen": "線画", "__none__": "なし"}[w]
        f = fl[(pid, lid)]
        L.append(dict(page=pid, lid=lid, R=r["R"], B0=r["B0"], a=a, old=v, new=reh.get(k),
                      flag=int(f["flag_line"]), S1=int(f["S1"]), S2=int(f["S2"]), cmp=f["r_alpha"] != ""))
    return L, drop


def stats(L, q):
    err = [o for o in L if (o["R"] == "線画") != (o["a"] == "線画")]
    over = [o for o in err if o["R"] == "線画"]
    miss = [o for o in err if o["R"] != "線画"]
    k = sum(o["flag"] for o in err)
    p = binom_sf(k, len(err), q) if err else float("nan")
    by = collections.defaultdict(list)
    for o in L:
        by[o["page"]].append(o)
    agree = collections.Counter()
    for P in by.values():
        A = {o["lid"] for o in P if o["a"] == "線画"}
        agree["R"] += A == {o["lid"] for o in P if o["R"] == "線画"}
        agree["B0"] += A == {o["lid"] for o in P if o["B0"] == "線画"}
        agree["印で直す"] += A == {o["lid"] for o in P if (o["a"] == "線画" if o["flag"] else o["R"] == "線画")}
    berr = [o for o in L if (o["B0"] == "線画") != (o["a"] == "線画")]
    return dict(n=len(L), A=sum(o["a"] == "線画" for o in L), err=len(err), over=len(over), miss=len(miss), k=k, p=p,
                S1=sum(o["S1"] for o in over), S2=sum(o["S2"] for o in miss), b0err=len(berr),
                b0over=sum(o["B0"] == "線画" for o in berr), pages=len(by), agree=agree)


def main():
    rule, fl, last, reh = load()
    q = sum(int(f["flag_line"]) for f in fl.values()) / len(fl)
    print("聞き直し %d 層の答え: %s" % (len(reh), dict(collections.Counter(reh.values()))))
    print("\n## 帰無値(先に印字。R3d と同じ)\n印の割合 = %.4f" % q)
    out = {}
    for name, pen in (("元の定義の値(R3d の判定のもの)", False), ("ペン入れの定義での値", True)):
        L, drop = build(rule, fl, last, reh, pen)
        s = stats(L, q)
        out[pen] = (L, s)
        print("\n## %s" % name)
        print("数えた層 %d(外した: %s)。作者の答えで%s %d 層" % (s["n"], dict(drop) or "なし", "ペン入れ" if pen else "線画", s["A"]))
        print("規則 R の誤り %d(言いすぎ %d・取りこぼし %d)/ B0 の誤り %d(言いすぎ %d)" % (
            s["err"], s["over"], s["miss"], s["b0err"], s["b0over"]))
        print("F1 と同じ式%s: 印が拾った %d / %d = %.4f 対 %.4f、片側二項 p = %.4g(S1 %d / %d・S2 %d / %d)" % (
            "(棒ではない)" if pen else "(R3d の判定: 落ちる)", s["k"], s["err"], s["k"] / s["err"] if s["err"] else float("nan"),
            q, s["p"], s["S1"], s["over"], s["S2"], s["miss"]))
        print("集合がそろう頁: R %d・B0 %d・印で直す %d / %d 頁" % (s["agree"]["R"], s["agree"]["B0"], s["agree"]["印で直す"], s["pages"]))

    print("\n## 聞き直しで変わった層")
    L0 = {(o["page"], o["lid"]): o for o in out[False][0]}
    ch = [o for o in out[True][0] if o["new"] == "pen"]
    print("「どちらでもない」→「ペン入れ」 %d 層。そのうち R が線画と言った層 %d(元の言いすぎ %d 層のうち)・B0 が線画と言った層 %d" % (
        len(ch), sum(o["R"] == "線画" for o in ch), out[False][1]["over"], sum(o["B0"] == "線画" for o in ch)))
    print("頁ごと(層 = 聞き直した層 / ペン入れに変わった / うち R 線画 / 印):")
    g = collections.defaultdict(list)
    for o in out[True][0]:
        if o["old"] == "__none__":
            g[o["page"]].append(o)
    for pid in sorted(g):
        G = g[pid]
        c = [o for o in G if o["new"] == "pen"]
        print("  %s 層 %3d / %2d / %2d / 印 %d" % (pid, len(G), len(c), sum(o["R"] == "線画" for o in c), sum(o["flag"] for o in c)))
    print("残った誤り(ペン入れの定義での値):")
    for o in out[True][0]:
        if (o["R"] == "線画") != (o["a"] == "線画"):
            f = fl[(o["page"], o["lid"])]
            print("  %s L%s R=%s 作者=%s(元 %s)印=%s 比=(%s, %s, %s)" % (
                o["page"], o["lid"], o["R"], "ペン入れ" if o["a"] == "線画" else o["a"], o["old"],
                ",".join(n for n in ("S1", "S2") if o[n]) or "なし", f["r_alpha"] or "—", f["r_colour"] or "—", f["r_width"] or "—"))


if __name__ == "__main__":
    main()
