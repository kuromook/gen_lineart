# -*- coding: utf-8 -*-
"""R4d: 縁の列で「陰影」を当てる(登録 config/prereg_r4d_brush_edge_20261212.md)。走らせる前に commit する。
57面(第1・2便の60面から 分からない 等を外す)。当てるもの: 陰影 / 陰影でない(面・両方)
候補の順: edge_soft 大 / fringe 大 / support 小(見た列)。しきい値 = 学ぶ面の 5〜95% 分位。正答最大、同点は候補の順・分位の小さい方
主: 頁を抜く交差検証の正答 k / 57。帰無値 多数派 39/57 = 0.684。棒: k/57 > 0.684 かつ 片側二項 p < 0.05 → k >= 46
列: panel-cut pc17 r4d_edge_columns(sha を確かめ、面の表 v1 の鍵と面積の一致を確かめる)
出力: data/census/r4_20261211/r4d_score_20261213.txt
"""
import collections, csv, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from score_r4b import sha, binom_sf, quantile, pred, QS, FT, FT_SHA, ANS as ANS1, ANS_SHA as ANS1_SHA, LIST as LIST1, LIST_SHA as LIST1_SHA
from score_r4c_batch2 import load, ANS2, LIST2, LIST2_SHA, HELD

ANS2_SHA = "dcbf0f81dcc55e31c5f6160fdb29204f2c444318a662f0c6b10a3646fe5e30f7"
EDGE = "../lineart-panel-cut/data/pc17/r4d_edge_columns/r4d_edge_columns_20261212.csv"
EDGE_SHA = "e8ac807d1e5e21b61bc5aa82b74d142344f97d9bd97c9876146dbcadccc81bc1"
CANDS = [("edge_soft", +1), ("fringe", +1), ("support", -1)]
N_EXP, Q0 = 57, 39 / 57


def select(M, cands=CANDS):
    best = None
    for ci, c in enumerate(cands):
        for qi, q in enumerate(QS):
            t = quantile([o[c[0]] for o in M], q)
            acc = sum(pred(o, c, t) == o["y"] for o in M)
            key = (acc, -ci, -qi)
            if best is None or key > best[0]:
                best = (key, c, t, acc, q)
    return best


def cv(M, cands=CANDS):
    hits, chosen, wrong = 0, collections.Counter(), []
    for pg in sorted({o["page"] for o in M}):
        b = select([o for o in M if o["page"] != pg], cands)
        for o in M:
            if o["page"] != pg:
                continue
            ok = pred(o, b[1], b[2]) == o["y"]
            hits += ok
            chosen[b[1][0]] += 1
            if not ok:
                wrong.append((o, b))
    return hits, chosen, wrong


def main():
    for p, h in ((ANS1, ANS1_SHA), (LIST1, LIST1_SHA), (ANS2, ANS2_SHA), (LIST2, LIST2_SHA), (FT, FT_SHA), (EDGE, EDGE_SHA)):
        assert sha(p) == h, p
    print("答え 2・面の一覧 2・面の表 v1・縁の列 の sha256: 6つとも一致")
    edge = {r["id"]: r for r in csv.DictReader(open(EDGE, encoding="utf-8"))}
    assert len(edge) == 60
    M, drop = [], collections.Counter()
    for lst, ans in ((LIST1, ANS1), (LIST2, ANS2)):
        faces, _, Mb, d = load(lst, ans)
        drop.update(d)
        for k, f in faces.items():
            e = edge[k]
            assert (e["pc_page_id"], e["layer_id"], e["panel_layer_id"], e["panel_comp_idx"], e["comp_idx"], e["area"]) == (
                f["pc_page_id"], f["layer_id"], f["panel_layer_id"], f["panel_comp_idx"], f["comp_idx"], f["area"]), k
        for o in Mb:
            e = edge[o["id"]]
            o["edge_soft"], o["fringe"] = float(e["edge_soft"]), float(e["fringe"])
            o["ring_out"] = int(e["ring2_outside_panel_px"]) + int(e["ring8_outside_panel_px"])
            o["ring_zero"] = int(e["ring8_px"]) == 0
        M += Mb
    n, s = len(M), sum(o["y"] for o in M)
    print("面 %d(外した(理由別): %s)。陰影 %d・面 %d・両方 %d" % (n, dict(drop), s, sum(o["v"] == "face" for o in M),
                                                       sum(o["v"] == "mixed" for o in M)))
    print("  縁の列の鍵・面積は 60面とも一覧と一致。輪の画素 0 の面: %d・輪がコマの外にはみ出した面: %d" % (
        sum(o["ring_zero"] for o in M), sum(o["ring_out"] > 0 for o in M)))
    assert n == N_EXP and s == 39

    print("\n## 帰無値(先に印字): 多数派(全部陰影) %d/%d = %.3f" % (s, n, Q0))
    kmin = next(k for k in range(n + 1) if k / n > Q0 and binom_sf(k, n, Q0) < 0.05)
    print("  棒に届く最小の正答: %d/%d(p = %.4f)" % (kmin, n, binom_sf(kmin, n, Q0)))
    for nm, f in (("年代", "era"), ("塗りの種類", "kind")):
        g = collections.defaultdict(list)
        for o in M:
            g[o[f]].append(o)
        for kk, os_ in sorted(g.items()):
            ss = sum(o["y"] for o in os_)
            print("  %s %s: 多数派の正答 %d/%d" % (nm, kk, max(ss, len(os_) - ss), len(os_)))

    print("\n## 主: 頁を抜く交差検証(第1・2便の頁を合わせて抜く)")
    k, chosen, wrong = cv(M)
    p = binom_sf(k, n, Q0)
    ok = k / n > Q0 and p < 0.05
    print("  正答 %d/%d = %.3f 対 %.3f、片側二項 p = %.4g → **%s**" % (k, n, k / n, Q0, p, "通る" if ok else "落ちる(棒に届かない)"))
    print("  抜いた頁ごとに選ばれた候補(面の数で):", dict(chosen))
    print("  間違えた面:")
    for o, b in wrong:
        print("    %s %s %s %s 作者=%s 予測=%s(%s %.4g)edge_soft %.3f fringe %.3f support %.3f" % (
            o["id"], o["era"], o["kind"], o["work"], o["v"], "陰影" if pred(o, b[1], b[2]) else "陰影でない", b[1][0], b[2],
            o["edge_soft"], o["fringe"], o["support"]))

    print("\n## 印字だけ(棒なし)")
    for c in CANDS:
        kk, _, _ = cv(M, [c])
        print("  候補 %s だけの交差検証の正答 %d/%d" % (c[0], kk, n))
    b = select(M)
    print("  57面全部で選んだ(凍らせる): %s %s %.6g(分位 %.2f)学ぶ面の正答 %d/%d" % (
        b[1][0], ">" if b[1][1] > 0 else "<", b[2], b[4], b[3], n))
    Mh = [o for o in M if o["id"] not in HELD]
    kh, _, _ = cv(Mh)
    sh = sum(o["y"] for o in Mh)
    print("  保留の頁の面を除いた %d面(名前付き): 交差検証の正答 %d/%d・多数派 %d/%d" % (len(Mh), kh, len(Mh), max(sh, len(Mh) - sh), len(Mh)))

    print("\n  新しい列の分布(中央値 [最小, 最大])")

    def dist(xs):
        return "%.3f [%.3f, %.3f]" % (quantile(xs, 0.5), min(xs), max(xs)) if xs else "-"
    groups = [("答え", "v", None), ("年代", "era", None), ("塗りの種類", "kind", None)]
    for nm, f, _ in groups:
        g = collections.defaultdict(list)
        for o in M:
            g[(o[f], o["v"]) if f != "v" else o["v"]].append(o)
        for kk, os_ in sorted(g.items()):
            print("    %s %s n %d: edge_soft %s / fringe %s / edge_soft>0 の面 %d" % (
                nm, kk, len(os_), dist([o["edge_soft"] for o in os_]), dist([o["fringe"] for o in os_]),
                sum(o["edge_soft"] > 0 for o in os_)))
    print("  面ごとの値:")
    for o in sorted(M, key=lambda o: (o["v"], o["id"])):
        print("    %-6s %-5s edge_soft %.3f fringe %.3f support %.3f %s %s %s" % (o["id"], o["v"], o["edge_soft"], o["fringe"],
                                                                         o["support"], o["era"], o["kind"], o["work"]))


if __name__ == "__main__":
    main()
