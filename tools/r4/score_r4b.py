# -*- coding: utf-8 -*-
"""R4b: 面の列 1つとしきい値 1つで「陰影」を当てる(登録 config/prereg_r4b_shade_predictor_20261212.md)。走らせる前に commit する。
27面(第1便の30面から分からない 3 を外す)。当てるもの: 陰影 / 陰影でない(面・両方)
候補: support 小 / leak 大 / 詰まり area÷bbox 小。しきい値 = 学ぶ面の 5〜95% 分位。正答最大、同点は候補の順・分位の小さい方
主: 頁を抜く交差検証の正答 k / 27。棒: k/27 > 0.704 かつ 片側二項 p < 0.05(帰無 0.704)→ k ≥ 24
出力: data/census/r4_20261211/r4b_score_20261212.txt
"""
import collections, csv, hashlib, json, math

D = "data/census/r4_20261211"
ANS = D + "/r4_answers.jsonl"
ANS_SHA = "7d329e6184c9b226da5a0f377601674c42090e4332b81884be46e363b4877a34"
LIST = D + "/r4_faces_batch1.csv"
LIST_SHA = "1cfeb72258aa07433cb9a0f9db3475e2a1799f19183a131faedac04a37bd73cf"
FT = "../lineart-panel-cut/data/pc16/face_table_v1_20261210.jsonl"
FT_SHA = "4d4dbf693368ba04031a00e9df55d66db06e94c182a467bf3816148e5940d2b1"
HELD = {"s26", "s28", "s29"}
Q0 = 19 / 27
CANDS = [("support", -1), ("leak", +1), ("fill", -1)]  # 向き: +1 = 大きいと陰影
QS = [i / 20 for i in range(1, 20)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def binom_sf(k, n, q):
    return sum(math.comb(n, i) * q ** i * (1 - q) ** (n - i) for i in range(k, n + 1))


def quantile(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def pred(o, c, t):
    name, d = c
    return d * o[name] > d * t


def select(M):
    best = None
    for ci, c in enumerate(CANDS):
        for qi, q in enumerate(QS):
            t = quantile([o[c[0]] for o in M], q)
            acc = sum(pred(o, c, t) == o["y"] for o in M)
            key = (acc, -ci, -qi)
            if best is None or key > best[0]:
                best = (key, c, t, acc, q)
    return best


def main():
    for p, h in ((ANS, ANS_SHA), (LIST, LIST_SHA), (FT, FT_SHA)):
        assert sha(p) == h, p
    print("答え・面の一覧・面の表 v1 の sha256: 3つとも一致")
    faces = {r["id"]: r for r in csv.DictReader(open(LIST, encoding="utf-8"))}
    keys = {(r["pc_page_id"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["panel_comp_idx"]), int(r["comp_idx"])): k
            for k, r in faces.items()}
    col = {}
    for l in open(FT, encoding="utf-8"):
        r = json.loads(l)
        k = (r["pc_page_id"], r["layer_id"], r["panel_layer_id"], r["panel_comp_idx"], r["comp_idx"])
        if k in keys:
            col[keys[k]] = r
    assert set(col) == set(faces), "面の表で引けない面がある"
    last = {}
    for l in open(ANS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            last[r["item_id"]] = r["value"]
    M, drop = [], collections.Counter()
    for k in sorted(faces):
        v = last[k]
        if v not in ("shade", "face", "mixed"):
            drop[v] += 1
            continue
        r = col[k]
        x0, y0, x1, y1 = r["bbox"]
        M.append(dict(id=k, page=faces[k]["pc_page_id"], era=faces[k]["era"], kind=faces[k]["fill_kind"], work=faces[k]["work"],
                      v=v, y=v == "shade", support=r["support"], leak=r["leak"], fill=r["area"] / max(1, (x1 - x0) * (y1 - y0))))
    n = len(M)
    print("面 %d(外した: %s)。陰影 %d・陰影でない %d" % (n, dict(drop), sum(o["y"] for o in M), sum(not o["y"] for o in M)))
    assert n == 27

    print("\n## 帰無値(先に印字): 多数派(全部陰影)")
    print("  全体 %d/%d = %.3f" % (sum(o["y"] for o in M), n, sum(o["y"] for o in M) / n))
    for nm, f in (("年代", "era"), ("塗りの種類", "kind")):
        g = collections.defaultdict(list)
        for o in M:
            g[o[f]].append(o)
        for kk, os_ in sorted(g.items()):
            s = sum(o["y"] for o in os_)
            print("  %s %s: 多数派の正答 %d/%d" % (nm, kk, max(s, len(os_) - s), len(os_)))

    def cv(M, cands_override=None):
        hits, rows = 0, []
        for pg in sorted({o["page"] for o in M}):
            tr = [o for o in M if o["page"] != pg]
            te = [o for o in M if o["page"] == pg]
            b = select(tr) if cands_override is None else cands_override(tr)
            for o in te:
                ok = pred(o, b[1], b[2]) == o["y"]
                hits += ok
                rows.append((o, ok, b))
        return hits, rows

    print("\n## 主: 頁を抜く交差検証")
    k, rows = cv(M)
    p = binom_sf(k, n, Q0)
    ok = k / n > Q0 and p < 0.05
    print("  正答 %d/%d = %.3f 対 %.3f、片側二項 p = %.4g → **%s**" % (k, n, k / n, Q0, p, "通る" if ok else "落ちる(棒に届かない)"))
    print("  抜いた頁ごとに選ばれた候補:", dict(collections.Counter(b[1][0] for _, _, b in rows)))
    print("  間違えた面:")
    for o, okk, b in rows:
        if not okk:
            print("    %s %s %s %s 作者=%s 予測=%s(%s)support %.3f leak %.3f fill %.3f" % (
                o["id"], o["era"], o["kind"], o["work"], o["v"], "陰影" if pred(o, b[1], b[2]) else "陰影でない", b[1][0],
                o["support"], o["leak"], o["fill"]))

    print("\n## 印字だけ(棒なし)")
    b = select(M)
    print("  27面全部で選んだ(凍らせる): %s %s %.6g(分位 %.2f)学ぶ面の正答 %d/27" % (
        b[1][0], ">" if b[1][1] > 0 else "<", b[2], b[4], b[3]))
    for ci, c in enumerate(CANDS):
        kk, _ = cv(M, lambda tr, c=c: max(((sum(pred(o, c, quantile([x[c[0]] for x in tr], q)) == o["y"] for o in tr), -qi), c,
                                            quantile([x[c[0]] for x in tr], q), 0, q) for qi, q in enumerate(QS)))
        print("  候補 %s だけの交差検証の正答 %d/27" % (c[0], kk))
    M24 = [o for o in M if o["id"] not in HELD]
    k24, _ = cv(M24)
    s24 = sum(o["y"] for o in M24)
    print("  保留の頁の面を除いた 24面(名前付き): 交差検証の正答 %d/%d・多数派 %d/%d" % (k24, len(M24), s24, len(M24)))
    print("  面ごとの値:")
    for o in sorted(M, key=lambda o: (o["v"], o["id"])):
        print("    %s %-5s support %.3f leak %9.3f fill %.3f %s %s" % (o["id"], o["v"], o["support"], o["leak"], o["fill"], o["era"], o["kind"]))


if __name__ == "__main__":
    main()
