# -*- coding: utf-8 -*-
"""R3f の印 β・γ を R3d の17頁で選び、凍らせる(登録 config/prereg_r3f_beta_split_20261208.md)。走らせる前に commit する。
材料: 凍らせた R が線画と言った層(どの段でも「分からない」の層は外す)。当たり = 作者の答えが線画(狭)でない
列の候補 10 = 5列 × (素 / 頁の中の比)。向きは登録で先に決めたもの。γ も同じ10通り(登録「1列と1つのしきい値」、候補の表を共有)
しきい値 = 材料の値の 5%〜95%(5% 刻み)。目的 = 当たり − 外れ、同点は外す層の少ない方、次に候補の順
交差検証 = 頁を1つずつ抜き、残り16頁で選ぶ手順ごと(β → γ)をやり直して抜いた頁に当てる。目的の和が 0 以下の印は凍らせない
出力: data/census/r3f_20261208/r3f_marks_frozen_20261208.json・r3f_marks_r3d_20261208.csv、ログは標準出力
使い方: ./venv/bin/python tools/r3/freeze_beta_r3f.py | tee data/census/r3f_20261208/r3f_freeze_log_20261208.txt
"""
import collections, csv, io, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import sha
from score_r3e_pen import load, V
from print_r3e2_split import SPL, SPL_SHA

STATS = "data/census/r3_layer_stats_20261205/r3_layer_stats_20261205.csv"
OUTD = "data/census/r3f_20261208"
COLS = [  # (名前, 値の式, 向き +1 = 大きいとベタらしい)
    ("width_median", lambda s: f(s, "width_median"), +1),
    ("ink_per_skel", lambda s: f(s, "n_px_a_ge26") / f(s, "skel_px") if f(s, "skel_px") > 0 else float("inf"), +1),
    ("grey_le16_frac", lambda s: f(s, "grey_le16_frac"), +1),
    ("alpha_ge250_frac", lambda s: f(s, "alpha_ge250_frac"), +1),
    ("endpoint_density", lambda s: f(s, "skel_endpoints") / f(s, "skel_px") if f(s, "skel_px") > 0 else 0.0, -1),
]
QS = [i / 20 for i in range(1, 20)]


def f(s, k):
    return float(s[k])


def quantile(xs, q):
    xs = sorted(x for x in xs if x == x and abs(x) != float("inf"))
    if not xs:
        return None
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def features(rows, st):
    """rows: 頁の全層(R の線画を含む)。比は頁の R の線画の層の中央値で割る"""
    by = collections.defaultdict(list)
    for o in rows:
        by[o["page"]].append(o)
    for P in by.values():
        lines = [o for o in P if o["R"] == "線画"]
        for name, fn, _ in COLS:
            for o in P:
                o["raw:" + name] = fn(st[(o["page"], o["lid"])])
            med = statistics.median([o["raw:" + name] for o in lines]) if lines else None
            for o in P:
                x = o["raw:" + name]
                if med is None:
                    o["ratio:" + name] = None
                elif med == 0:
                    o["ratio:" + name] = 1.0 if x == 0 else float("inf")
                elif med == float("inf"):
                    o["ratio:" + name] = 1.0 if x == float("inf") else 0.0
                else:
                    o["ratio:" + name] = x / med


CANDS = [(kind, name, d) for name, _, d in COLS for kind in ("raw", "ratio")]


def hit(o, c, t):
    kind, name, d = c
    x = o[kind + ":" + name]
    return x is not None and d * x > d * t


def select(M):
    """M: 材料の層。最良の (候補, しきい値, 目的, 外す数) を返す。無ければ None"""
    best = None
    for ci, c in enumerate(CANDS):
        vals = [o[c[0] + ":" + c[1]] for o in M if o[c[0] + ":" + c[1]] is not None]
        for q in QS:
            t = quantile(vals, q)
            if t is None:
                continue
            fl = [o for o in M if hit(o, c, t)]
            obj = sum(o["nonline"] for o in fl) - sum(not o["nonline"] for o in fl)
            key = (obj, -len(fl), -ci)
            if best is None or key > best[0]:
                best = (key, c, t, obj, len(fl), q)
    return best


def run_stage(M):
    b = select(M)
    rest = [o for o in M if not hit(o, b[1], b[2])] if b else M
    g = select(rest)
    return b, g


def main():
    os.makedirs(OUTD, exist_ok=True)
    rule, fl, last, reh = load()
    assert sha(SPL) == SPL_SHA
    assert sha(STATS) == open(STATS[:-4] + ".sha256").read().split()[0], "統計量の表の sha が納品とちがう"
    print("統計量の表 sha256:", sha(STATS))
    spl = {}
    for l in open(SPL, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            spl[r["item_id"]] = r["value"]
    st = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(STATS, encoding="utf-8"))}
    rows, drop = [], collections.Counter()
    for (pid, lid), r in sorted(rule.items()):
        k = "%s:L%s" % (pid, lid)
        rows.append(dict(page=pid, lid=lid, R=r["R"], v=last[k], w=reh.get(k), s=spl.get(k)))
    features(rows, st)
    M = []
    for o in rows:
        if o["R"] != "線画":
            continue
        if "__unknown__" in (o["v"], o["w"], o["s"]):
            drop["分からない(どこかの段)"] += 1
            continue
        o["nonline"] = o["s"] != "line"
        M.append(o)
    print("材料: R の線画 %d 層(外した: %s)。線画(狭)でない %d(ベタ %d・書き足し %d・ペン入れでない %d)" % (
        len(M), dict(drop), sum(o["nonline"] for o in M), sum(o["s"] == "beta" for o in M), sum(o["s"] == "add" for o in M),
        sum(o["s"] is None for o in M)))

    # 全17頁で選ぶ
    b, g = run_stage(M)
    for nm, x in (("β", b), ("γ", g)):
        if x:
            print("%s: %s %s %s %.6g(分位 %.2f)目的 %d・外す %d" % (nm, x[1][0], x[1][1], ">" if x[1][2] > 0 else "<", x[2], x[5], x[3], x[4]))
    # 候補ごとの最良も印字(見るため)
    print("候補ごとの最良(全17頁、β の段):")
    for c in CANDS:
        bb = None
        vals = [o[c[0] + ":" + c[1]] for o in M if o[c[0] + ":" + c[1]] is not None]
        for q in QS:
            t = quantile(vals, q)
            if t is None:
                continue
            F = [o for o in M if hit(o, c, t)]
            obj = sum(o["nonline"] for o in F) - sum(not o["nonline"] for o in F)
            if bb is None or (obj, -len(F)) > (bb[0], -bb[1]):
                bb = (obj, len(F), q, t, collections.Counter(o["s"] or "none" for o in F))
        print("  %-5s %-17s 目的 %3d・外す %3d(分位 %.2f, t=%.4g)内訳 %s" % (c[0], c[1], bb[0], bb[1], bb[2], bb[3], dict(bb[4])))

    # 交差検証
    cv = {"β": [0, 0, 0], "γ": [0, 0, 0]}  # 当たり・外れ・外す
    print("交差検証(頁を1つずつ抜く):")
    for pid in sorted({o["page"] for o in M}):
        tr = [o for o in M if o["page"] != pid]
        te = [o for o in M if o["page"] == pid]
        bb, gg = run_stage(tr)
        rest = te
        line = []
        for nm, x in (("β", bb), ("γ", gg)):
            if not x:
                line.append("%s なし" % nm)
                continue
            F = [o for o in rest if hit(o, x[1], x[2])]
            h = sum(o["nonline"] for o in F)
            cv[nm][0] += h
            cv[nm][1] += len(F) - h
            cv[nm][2] += len(F)
            line.append("%s %s:%s 当たり %d / 外す %d" % (nm, x[1][0], x[1][1], h, len(F)))
            rest = [o for o in rest if not hit(o, x[1], x[2])]
        print("  %s %s" % (pid, " / ".join(line)))
    keep = {}
    for nm, x in (("β", b), ("γ", g)):
        h, m, n = cv[nm]
        ok = x is not None and h - m > 0
        print("交差検証 %s: 当たり %d・外れ %d(外す %d)目的 %d → %s" % (nm, h, m, n, h - m, "凍らせる" if ok else "凍らせない(腕を落とす)"))
        if ok:
            keep[nm] = dict(kind=x[1][0], column=x[1][1], direction=">" if x[1][2] > 0 else "<", threshold=x[2], quantile=x[5],
                            train_objective=x[3], train_removed=x[4], cv_hits=h, cv_misses=m)
    if "β" not in keep:
        keep.pop("γ", None)
        print("β を凍らせないので γ も凍らせない(γ は β の後の段)")
    spec = dict(registration="config/prereg_r3f_beta_split_20261208.md", stats_sha256=sha(STATS), split_answers_sha256=SPL_SHA,
                ratio_base="頁の R の線画の層の中央値", marks=keep)
    p = OUTD + "/r3f_marks_frozen_20261208.json"
    json.dump(spec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    q = OUTD + "/r3f_marks_r3d_20261208.csv"
    with io.open(q, "w", encoding="utf-8", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["page_id", "layer_id", "R", "answer", "beta", "gamma"])
        for o in M:
            bf = "β" in keep and hit(o, b[1], b[2])
            gf = (not bf) and "γ" in keep and hit(o, g[1], g[2])
            wr.writerow([o["page"], o["lid"], o["R"], o["s"] or "none", int(bf), int(gf)])
    print("凍らせた:", json.dumps(keep, ensure_ascii=False))
    print("sha256", p, sha(p))
    print("sha256", q, sha(q))


if __name__ == "__main__":
    main()
