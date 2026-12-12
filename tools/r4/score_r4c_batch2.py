# -*- coding: utf-8 -*-
"""R4 第2便の印字と、凍らせた R4b の規則の確かめ(登録 config/prereg_r4_shade_vs_face_20261210.md 追補2 と「第2便で凍らせた規則を確かめる」)。
走らせる前に commit する。
凍らせた規則: fill(area ÷ bbox の面積)< 0.577508 なら陰影(R4b、27面全部で選んだ)
主: 第2便で 陰影・面・両方 の n 面の正答 k。帰無値 = 第2便の多数派の正答率 m を先に印字。棒: k/n > max(0.704, m) かつ 片側二項 p < 0.05
外す: 線・描き文字・効果など / コマの切り方がおかしい / どれでもない / 分からない(理由別)
印字だけ(名前付き・棒ではない): 第1便 + 第2便を合わせた頁を抜く交差検証(R4b と同じ選び方)/ 保留の頁の面(b2_22・b2_26)を除いた値
出力: data/census/r4_20261211/r4c_batch2_score_20261212.txt
"""
import collections, csv, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from score_r4b import sha, binom_sf, select, pred, FT, FT_SHA, ANS as ANS1, ANS_SHA as ANS1_SHA, LIST as LIST1, LIST_SHA as LIST1_SHA

D = "data/census/r4_20261211"
ANS2 = D + "/r4_answers_b2.jsonl"
LIST2 = D + "/r4_faces_batch2.csv"
LIST2_SHA = "d62597a7e12c16c8244ea621ddc4b3d12cc979de3f3a9c1aead65c3a2952ae1d"
RULE = (("fill", -1), 0.577508)
Q0 = 19 / 27
HELD = {"s26", "s28", "s29", "b2_22", "b2_26"}
NAME = {"shade": "陰影", "face": "面", "mixed": "両方", "neither": "線・描き文字・効果など", "bad_panel": "コマの切り方がおかしい"}


def load(lst, ans):
    faces = {r["id"]: r for r in csv.DictReader(open(lst, encoding="utf-8"))}
    keys = {(r["pc_page_id"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["panel_comp_idx"]), int(r["comp_idx"])): k
            for k, r in faces.items()}
    col = {}
    for l in open(FT, encoding="utf-8"):
        r = json.loads(l)
        k = (r["pc_page_id"], r["layer_id"], r["panel_layer_id"], r["panel_comp_idx"], r["comp_idx"])
        if k in keys:
            col[keys[k]] = r
    assert set(col) == set(faces)
    last = {}
    for l in open(ans, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            last[r["item_id"]] = r
    assert set(last) == set(faces), "答えがそろっていない"
    M, drop = [], collections.Counter()
    for k in sorted(faces):
        v = last[k]["value"]
        if v not in ("shade", "face", "mixed"):
            drop[NAME.get(v, v)] += 1
            continue
        r = col[k]
        x0, y0, x1, y1 = r["bbox"]
        M.append(dict(id=k, page=faces[k]["pc_page_id"], era=faces[k]["era"], kind=faces[k]["fill_kind"], work=faces[k]["work"],
                      v=v, y=v == "shade", support=r["support"], leak=r["leak"], fill=r["area"] / max(1, (x1 - x0) * (y1 - y0))))
    return faces, last, M, drop


def cv(M):
    hits = 0
    for pg in sorted({o["page"] for o in M}):
        b = select([o for o in M if o["page"] != pg])
        hits += sum(pred(o, b[1], b[2]) == o["y"] for o in M if o["page"] == pg)
    return hits


def main():
    for p, h in ((ANS1, ANS1_SHA), (LIST1, LIST1_SHA), (LIST2, LIST2_SHA), (FT, FT_SHA)):
        assert sha(p) == h, p
    print("第2便の答え sha256:", sha(ANS2))
    faces, last, M, drop = load(LIST2, ANS2)
    print("第2便 面 %d・答えの内訳: %s" % (len(last), dict(collections.Counter(NAME.get(r["value"], r["value"]) for r in last.values()))))
    print("  外した(理由別):", dict(drop) or "なし")
    cm = {k: r["comment"] for k, r in sorted(last.items()) if r.get("comment", "").strip()}
    print("  一言:", cm or "なし")
    bad = [(k, faces[k]["pc_page_id"], faces[k]["panel_layer_id"]) for k in sorted(faces) if last[k]["value"] == "bad_panel"]
    print("  コマの切り方がおかしい(panel-cut・census に返す):", bad)

    n = len(M)
    s = sum(o["y"] for o in M)
    m = max(s, n - s) / n
    q = max(Q0, m)
    print("\n## 帰無値(先に印字)")
    print("  第2便 n %d: 陰影 %d・陰影でない %d(面 %d・両方 %d)。多数派の正答率 m = %.3f。棒の帰無 max(0.704, m) = %.3f" % (
        n, s, n - s, sum(o["v"] == "face" for o in M), sum(o["v"] == "mixed" for o in M), m, q))
    kmin = next((k for k in range(n + 1) if k / n > q and binom_sf(k, n, q) < 0.05), None)
    print("  棒に届く最小の正答: %s" % (("%d/%d" % (kmin, n)) if kmin is not None else "無い(n では届かない → 判定できない)"))

    print("\n## 主: 凍らせた規則 fill < %.6g を第2便に当てる" % RULE[1])
    k = sum(pred(o, RULE[0], RULE[1]) == o["y"] for o in M)
    p = binom_sf(k, n, q)
    ok = k / n > q and p < 0.05
    print("  正答 %d/%d = %.3f 対 %.3f、片側二項 p = %.4g → **%s**" % (k, n, k / n, q, p, "通る" if ok else "落ちる(棒に届かない)"))
    cm2 = collections.Counter((o["v"], "陰影" if pred(o, RULE[0], RULE[1]) else "陰影でない") for o in M)
    print("  作者 × 予測:", {"%s→%s" % kk: v for kk, v in sorted(cm2.items())})
    for nm, f in (("年代", "era"), ("塗りの種類", "kind")):
        g = collections.defaultdict(list)
        for o in M:
            g[o[f]].append(o)
        for kk, os_ in sorted(g.items()):
            ss = sum(o["y"] for o in os_)
            print("  %s %s: 規則 %d/%d・多数派 %d/%d" % (nm, kk, sum(pred(o, RULE[0], RULE[1]) == o["y"] for o in os_), len(os_),
                                                  max(ss, len(os_) - ss), len(os_)))

    print("\n## 印字だけ(名前付き・棒ではない)")
    M2h = [o for o in M if o["id"] not in HELD]
    print("  保留の頁の面を除いた第2便 n %d: 規則 %d・陰影 %d" % (len(M2h), sum(pred(o, RULE[0], RULE[1]) == o["y"] for o in M2h),
                                                   sum(o["y"] for o in M2h)))
    _, _, M1, _ = load(LIST1, ANS1)
    A = M1 + M
    sa = sum(o["y"] for o in A)
    print("  第1便 + 第2便 n %d: 陰影 %d・面 %d・両方 %d / 多数派 %d/%d = %.3f" % (
        len(A), sa, sum(o["v"] == "face" for o in A), sum(o["v"] == "mixed" for o in A), max(sa, len(A) - sa), len(A),
        max(sa, len(A) - sa) / len(A)))
    print("  第1便 + 第2便 の頁を抜く交差検証(R4b と同じ選び方): %d/%d" % (cv(A), len(A)))
    b = select(A)
    print("  第1便 + 第2便 全部で選んだ: %s %s %.6g(分位 %.2f)学ぶ面の正答 %d/%d" % (b[1][0], ">" if b[1][1] > 0 else "<", b[2], b[4], b[3], len(A)))
    print("  第2便の面ごと:")
    for o in sorted(M, key=lambda o: (o["v"], o["id"])):
        print("    %s %-5s support %.3f leak %9.3f fill %.3f %s %s %s" % (o["id"], o["v"], o["support"], o["leak"], o["fill"], o["era"],
                                                                     o["kind"], o["work"]))


if __name__ == "__main__":
    main()
