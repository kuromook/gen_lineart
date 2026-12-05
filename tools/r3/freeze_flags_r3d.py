# -*- coding: utf-8 -*-
"""R3d: 統計量で「確かめたい層」に印を付ける手順のしきい値を、見た後の50頁で決めて凍らせる
(登録 config/prereg_r3d_rule_then_stat_check_20261205.md)。R3d の作者の答えは読まない。

頁の中で比べる(登録): 層の値 ÷ 同じ頁で規則 R(= B2k)が線画と言った層の値の中央値
  rα = alpha_p90 / 中央値               (α の濃さ。α>0 の画素の上から1割の値)
       試し1(凍らせていない)は alpha_median だった。α 1〜2 のもやが墨より多い層で中央値がもやを測る
       (1,704層のうち 108層で 26 未満)→ ユーザー 12-05「α の p90 に替える」
  rc = (255 − grey_median) / 中央値      (色の濃さ。灰にした色の暗さ)
  rw = width_median / 中央値             (線の太さ。従。S2 で塗りを外すためだけ)
印(形は走らせる前にここで決めた。値だけを格子から選ぶ):
  S1 R が線画と言った層で、g(rα, rc) < t      g は min(どちらかが薄い)か max(両方が薄い)。線の数は使わない
  S2 R が線画と言わなかった層で、min(rα, rc) ≥ u かつ 1/w ≤ rw ≤ w
  S3 R が下絵と言った層で S2 の条件 / S4 R がどちらとも言わなかった層で S1 の条件(印字だけ、棒なし)
選び方: 印の割合(S1 ∪ S2 の層 / 候補の層)≤ 0.20 の中で(凍らせる値は R3d の17頁の印の割合も ≤ 0.20。
  答えを読まずに数えられる。試し1 は 49頁 0.1970 → 17頁 0.2124 で超えた。ユーザー 12-05「17頁でも 0.20 以下を条件に足す」)、規則の線画の誤りを最も多く拾う値。同点は印の割合が小さい方、次に格子の順
  交差検証は作品フォルダーを1つずつ外す(外したフォルダーの値で拾えた数と印の割合を印字)。凍らせるのは49頁全部で選んだ値
材料: 段1 10頁・段2 20頁・R3c 19頁(r3c_15 は外す。中身が r3s2_14 と同じ。値がそろうかだけ点検)
  作者の「分からない」の層はしきい値の学びから外し、数を印字する(印の割合の分母には入れる)
  頁の線画の層が無い頁・中央値が 0 の頁は比べられないので、理由別に数えて印を付けない
出力: data/census/r3d_20261205/r3d_flags_frozen_20261205.csv・r3d_flags_thresholds_20261205.json、sha256 を印字
使い方: ./venv/bin/python tools/r3/freeze_flags_r3d.py
"""
import collections, csv, io, itertools, json, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import cands, rules, sha

STATS = "data/census/r3_layer_stats_20261205/r3_layer_stats_20261205.csv"
SEEN = [
    ("data/census/r3_stage1_20261130/r3_stage1_pages_20261130.csv", "data/census/r3c_20261204/r3_stage1_layers_v3_20261204.csv",
     ["data/census/r3_stage1_20261130/r3_answers.jsonl"]),
    ("data/census/r3_stage2_20261201/r3_stage2_pages_20261201.csv", "data/census/r3_stage2_20261201/r3_stage2_layers_20261201.csv",
     ["data/census/r3_stage2_20261201/r3_s2b1_answers.jsonl", "data/census/r3_stage2_20261201/r3_s2b2_answers.jsonl"]),
    ("data/census/r3c_20261204/r3c_pages_20261204.csv", "data/census/r3c_20261204/r3c_layers_20261204.csv",
     ["data/census/r3c_20261204/r3c_b1_answers.jsonl", "data/census/r3c_20261204/r3c_b2_answers.jsonl"]),
]
TWIN, TWIN_OF = "r3c_15", "r3s2_14"
V = "data/census/r3d_20261205"
NEW_LAYERS = V + "/r3d_layers_20261205.csv"
NEW_RULE = V + "/r3d_rule_frozen_20261205.csv"
OUT = V + "/r3d_flags_frozen_20261205.csv"
THR = V + "/r3d_flags_thresholds_20261205.json"
CAP = 0.20
AJ = {"sketch": "下絵", "other_sketch": "なし", "line": "線画", "__none__": "なし"}  # 別の頁・版の下絵は集合に入れない(R3c と同じ)

T_GRID = [0.0] + [round(0.1 * i, 1) for i in range(2, 10)] + [0.95]   # 0.0 = S1 を使わない
G_GRID = ["min", "max"]
U_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, math.inf]                      # inf = S2 を使わない
W_GRID = [1.25, 1.5, 2.0, 3.0, 5.0, math.inf]


def ratios(C, R, st, drop):
    """1頁の候補 → 層ごとの (rα, rc, rw) か None(比べられない理由を drop に数える)"""
    line = [st[(r["page_id"], r["layer_id"])] for r, k in zip(C, R) if k == "線画"]
    if not line:
        drop["頁に R の線画の層が無い(比べられない)"] += len(C)
        return [None] * len(C)
    med = lambda f: sorted(f(s) for s in line)[len(line) // 2] if len(line) % 2 else \
        sum(sorted(f(s) for s in line)[len(line) // 2 - 1:len(line) // 2 + 1]) / 2
    fa = lambda s: float(s["alpha_p90"])
    fc = lambda s: 255.0 - float(s["grey_median"])
    fw = lambda s: float(s["width_median"])
    ma, mc, mw = med(fa), med(fc), med(fw)
    if min(ma, mc, mw) <= 0:
        drop["頁の線画の中央値が 0(比べられない)"] += len(C)
        return [None] * len(C)
    return [(fa(s) / ma, fc(s) / mc, fw(s) / mw) for s in (st[(r["page_id"], r["layer_id"])] for r in C)]


def flag(x, k, p):
    """x = (rα, rc, rw)、k = R の答え、p = (t, g, u, w) → (S1, S2, S3, S4)"""
    if x is None:
        return (0, 0, 0, 0)
    t, g, u, w = p
    ra, rc, rw = x
    faint = (min if g == "min" else max)(ra, rc) < t
    like = min(ra, rc) >= u and (1 / w <= rw <= w)
    return (int(k == "線画" and faint), int(k != "線画" and like), int(k == "下絵" and like), int(k == "なし" and faint))


def load_seen(st):
    rows, drop = [], collections.Counter()
    for pages, layers, answers in SEEN:
        work = {r["page_id"]: r["work_id"] for r in csv.DictReader(io.open(pages, encoding="utf-8"))}
        last = {}
        for a in answers:
            for l in open(a, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    last[r["item_id"]] = r["value"]
        for pid, C in sorted(cands(layers).items()):
            R = [b2k for _, _, b2k, _ in rules(C)]
            X = ratios(C, R, st, drop)
            for r, k, x in zip(C, R, X):
                rows.append(dict(page=pid, work=work[pid], lid=r["layer_id"], R=k, x=x,
                                 a=AJ.get(last["%s:L%s" % (pid, r["layer_id"])])))
    return rows, drop


def score(rows, p):
    n = len(rows)
    fl = caught = err = 0
    for o in rows:
        s1, s2, _, _ = flag(o["x"], o["R"], p)
        f = s1 or s2
        fl += f
        if o["a"] is None:
            continue
        e = (o["R"] == "線画") != (o["a"] == "線画")
        err += e
        caught += e and f
    return caught, err, fl, n


def choose(rows, new=None):
    best = None
    for p in itertools.product(T_GRID, G_GRID, U_GRID, W_GRID):
        c, e, f, n = score(rows, p)
        if f / n > CAP:
            continue
        if new is not None and sum(flag(x, k, p)[0] or flag(x, k, p)[1] for x, k in new) / len(new) > CAP:
            continue
        key = (-c, f)
        if best is None or key < best[0]:
            best = (key, p)
    return best[1]


def binom_sf(k, n, q):
    """P(X ≥ k)、X ~ Bin(n, q)"""
    return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def main():
    st = {(r["page_id"], r["layer_id"]): r for r in csv.DictReader(io.open(STATS, encoding="utf-8"))}
    print("統計量の表 sha256", sha(STATS), len(st), "層")
    rows, drop = load_seen(st)
    twin = [o for o in rows if o["page"] == TWIN]
    tw_same = sum(o["x"] == next(q["x"] for q in rows if q["page"] == TWIN_OF and q["lid"] == o["lid"]) for o in twin)
    print("r3c_15 と r3s2_14: 比の値がそろう層 %d / %d(r3c_15 は外す)" % (tw_same, len(twin)))
    rows = [o for o in rows if o["page"] != TWIN]
    unk = sum(o["a"] is None for o in rows)
    print("見た後の頁: %d 頁・%d 層・%d 作品フォルダー / 作者の「分からない」%d 層(学びから外す、分母には入れる)" % (
        len({o["page"] for o in rows}), len(rows), len({o["work"] for o in rows}), unk))
    for k, v in sorted(drop.items()):
        print("  比べられない層(理由別、印を付けない):", k, v, "(r3c_15 を含む数)")

    # 交差検証(作品フォルダーを1つずつ外す)
    works = sorted({o["work"] for o in rows})
    cc = ce = cf = cn = 0
    for w in works:
        p = choose([o for o in rows if o["work"] != w])
        c, e, f, n = score([o for o in rows if o["work"] == w], p)
        cc, ce, cf, cn = cc + c, ce + e, cf + f, cn + n
    q = cf / cn
    print("交差検証(作品フォルダー %d を1つずつ外す、見た後の値・棒ではない): 印の割合 %.4f(%d/%d)/ 線画の誤りを拾えた %d/%d = %.4f(帰無値 = 印の割合)片側二項 p = %.4g" % (
        len(works), q, cf, cn, cc, ce, cc / ce if ce else float("nan"), binom_sf(cc, ce, q)))

    # R3d の17頁の比(答えは読まない)。凍らせる値の印の割合の上限にだけ使う
    rule = {(r["page_id"], r["layer_id"]): r["R"] for r in csv.DictReader(io.open(NEW_RULE, encoding="utf-8"))}
    newx, nd = [], collections.Counter()
    for pid, C in sorted(cands(NEW_LAYERS).items()):
        R = [rule[(pid, r["layer_id"])] for r in C]
        assert R == [b2k for _, _, b2k, _ in rules(C)]
        newx += [(x, k, pid, r["layer_id"]) for r, k, x in zip(C, R, ratios(C, R, st, nd))]
    p = choose(rows, [(x, k) for x, k, _, _ in newx])
    c, e, f, n = score(rows, p)
    t, g, u, w = p
    print("凍らせる値: S1 t = %s(g = %s)/ S2 u = %s・w = %s" % (t, g, u, w))
    print("  49頁で(学んだ材料そのもの、見た後): 印の割合 %.4f(%d/%d)/ 線画の誤りを拾えた %d/%d" % (f / n, f, n, c, e))
    for name, idx in (("S1", 0), ("S2", 1)):
        fl = [o for o in rows if flag(o["x"], o["R"], p)[idx]]
        hit = sum(o["a"] is not None and ((o["R"] == "線画") != (o["a"] == "線画")) for o in fl)
        print("  %s: 印 %d 層・うち規則の線画の誤り %d" % (name, len(fl), hit))
    for name, idx in (("S3", 2), ("S4", 3)):
        fl = [o for o in rows if flag(o["x"], o["R"], p)[idx]]
        se = sum(o["a"] is not None and ((o["R"] == "下絵") != (o["a"] == "下絵")) for o in fl)
        print("  %s(印字だけ): 印 %d 層・うち規則の下絵の誤り %d" % (name, len(fl), se))
    print("所見2 の2頁(ペンブラシの下絵、見た後の頁・名前付きの印字):")
    for pid in ("r3s2_20", "r3s2_10"):
        for o in rows:
            if o["page"] == pid and (o["a"] == "下絵" or o["R"] == "下絵"):
                fs = flag(o["x"], o["R"], p)
                print("  %s L%s R=%s 作者=%s 比=%s 印=%s" % (pid, o["lid"], o["R"], o["a"],
                      "—" if o["x"] is None else "(%.2f, %.2f, %.2f)" % o["x"],
                      ",".join(n for n, v in zip(("S1", "S2", "S3", "S4"), fs) if v) or "なし"))

    json.dump({"t": t, "g": g, "u": None if u == math.inf else u, "w": None if w == math.inf else w, "cap": CAP,
               "grid": {"t": T_GRID, "g": G_GRID, "u": [None if x == math.inf else x for x in U_GRID],
                        "w": [None if x == math.inf else x for x in W_GRID]},
               "stats_sha256": sha(STATS), "rule_sha256": sha(NEW_RULE)},
              open(THR, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # R3d の17頁に印を付けて凍らせる(答えは読まない)
    out = []
    for x, k, pid, lid in newx:
            s = flag(x, k, p)
            out.append({"page_id": pid, "layer_id": lid, "R": k,
                        "r_alpha": "" if x is None else "%.4f" % x[0], "r_colour": "" if x is None else "%.4f" % x[1],
                        "r_width": "" if x is None else "%.4f" % x[2],
                        "S1": s[0], "S2": s[1], "S3": s[2], "S4": s[3], "flag_line": int(s[0] or s[1])})
    with io.open(OUT, "w", encoding="utf-8", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    nf = sum(o["flag_line"] for o in out)
    print("R3d 17頁: %d 層・線画の印 %d(印の割合 %.4f = F1 の帰無値)S1 %d・S2 %d / 下絵 S3 %d・S4 %d" % (
        len(out), nf, nf / len(out), sum(o["S1"] for o in out), sum(o["S2"] for o in out),
        sum(o["S3"] for o in out), sum(o["S4"] for o in out)))
    for k, v in sorted(nd.items()):
        print("  比べられない層(理由別):", k, v)
    print("しきい値", THR, "sha256", sha(THR))
    print("凍らせた印", OUT, "sha256", sha(OUT))


if __name__ == "__main__":
    main()
