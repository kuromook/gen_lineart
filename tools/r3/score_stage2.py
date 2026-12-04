# -*- coding: utf-8 -*-
"""R3 段2 の採点(登録 config/prereg_r3_page_sketch_line_sets_20261130.md 追補2)。

予測は答えの前に凍らせた r3_stage2_arms_frozen_20261201.csv を読む(sha256 を照合。ここで計算し直さない)。
単位は頁。分からない は層ごとに外して数える。
D1: B2 の「下絵の集合が作者と一致した頁」が B0 より多く、片方だけ一致した頁の片側符号検定 p < 0.05
D2: B2 の下絵の層の取りこぼし <= 0.30 かつ 的中 >= 0.70(20頁の層を合わせて)
線画: B0 = B2 なので棒なし、印字だけ。層(s)/(n)・作品フォルダー・年代札ごとに印字。鍵はここで初めて開く
使い方: ./venv/bin/python tools/r3/score_stage2.py
"""
import collections, csv, hashlib, io, json
from math import comb

V = "data/census/r3_stage2_20261201"
FROZEN = V + "/r3_stage2_arms_frozen_20261201.csv"
FROZEN_SHA = "3b43d1d797212efbad8504eff9457300b8a91412167b4f2348001b15edfbc36c"
PAGES = V + "/r3_stage2_pages_20261201.csv"
KEY = V + "/r3_stage2_pages_key_20261201.csv"
ANS = [(V + "/r3_s2b1_answers.jsonl", "r3_stage2_b1_20261202"), (V + "/r3_s2b2_answers.jsonl", "r3_stage2_b2_20261203")]
ARMS = ("B0", "B1", "B2")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sign_p(b, c):
    """片側: B2 だけ一致 b、B0 だけ一致 c。P(X >= b | n = b + c, 1/2)"""
    n = b + c
    if n == 0:
        return None
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def main():
    s = sha(FROZEN)
    assert s == FROZEN_SHA, ("凍らせた予測が変わっている", s)
    print("凍らせた予測 sha256 %s… 一致" % s[:16])
    pred = collections.defaultdict(dict)
    for r in csv.DictReader(io.open(FROZEN, encoding="utf-8")):
        pred[r["page_id"]][r["layer_id"]] = r
    pages = {r["page_id"]: r for r in csv.DictReader(io.open(PAGES, encoding="utf-8"))}
    key = {r["page_id"]: r for r in csv.DictReader(io.open(KEY, encoding="utf-8"))}
    skey = [k for k in next(iter(key.values())) if k != "page_id"]
    print("鍵の列", skey)
    last = {}
    for path, iid in ANS:
        print("答え", path, sha(path)[:16])
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                assert r["interview_id"] == iid, r
                last[r["item_id"]] = r
    drop = collections.Counter()
    per = {}
    for pid in sorted(pred):
        au = {}
        for lid in pred[pid]:
            v = last["%s:L%s" % (pid, lid)]["value"]
            if v == "__unknown__":
                drop["分からない(層を外す)"] += 1
                continue
            au[lid] = {"sketch": "下絵", "line": "線画"}.get(v, "なし")
        per[pid] = au
    assert len(per) == 20, len(per)
    print("読む条件: 20頁そろった。候補 %d 層" % sum(len(p) for p in pred.values()))
    for k, v in sorted(drop.items()):
        print("  外した: %s %d" % (k, v))
    for pid, r in last.items():
        if pid.endswith(":page") and r.get("comment", "").strip():
            print("  頁の一言", pid, r["comment"])

    match = {a: {} for a in ARMS}
    tot = {a: collections.Counter() for a in ARMS}
    strat = lambda pid: key[pid].get("stratum") or key[pid][skey[0]]
    rows = []
    for pid, au in per.items():
        aS = {k for k, v in au.items() if v == "下絵"}
        aL = {k for k, v in au.items() if v == "線画"}
        line = "%s(層 %s・%s)候補 %d / 作者 下絵 %d・線画 %d" % (pid, strat(pid), pages[pid]["work_id"].split("_")[1], len(pred[pid]), len(aS), len(aL))
        for a in ARMS:
            pS = {k for k in au if pred[pid][k][a] == "下絵"}
            pL = {k for k in au if pred[pid][k][a] == "線画"}
            match[a][pid] = (pS == aS, pL == aL)
            for role, P, A in (("下絵", pS, aS), ("線画", pL, aL)):
                tot[a][role + " 当たり"] += len(P & A)
                tot[a][role + " 予測"] += len(P)
                tot[a][role + " 作者"] += len(A)
            line += " | %s 下絵 %d/%d(予測 %d)%s" % (a, len(pS & aS), len(aS), len(pS), "" if pS == aS else " ×")
        pL0 = {k for k in au if pred[pid][k]["B0"] == "線画"}
        line += " | 線画 B0 %d/%d(予測 %d)%s" % (len(pL0 & aL), len(aL), len(pL0), "" if pL0 == aL else " ×")
        if not aS:
            line += " | 作者の下絵 0層(空の集合どうしは一致と数える)"
        rows.append(line)
    print("\n頁ごと:")
    for l in rows:
        print(" ", l)

    def tab(sel, label):
        n = len(sel)
        out = "  %-22s 頁 %2d" % (label, n)
        for a in ARMS:
            out += " | %s 下絵一致 %d" % (a, sum(match[a][p][0] for p in sel))
        out += " | 線画一致(B0=B2) %d" % sum(match["B0"][p][1] for p in sel)
        print(out)

    allp = sorted(per)
    print("\n頁ごとの集合の一致:")
    tab(allp, "全20頁")
    for sv in sorted({strat(p) for p in allp}):
        tab([p for p in allp if strat(p) == sv], "層 %s" % sv)
    for yv in sorted({pages[p]["work_id"].split("_")[1] for p in allp}):
        tab([p for p in allp if pages[p]["work_id"].split("_")[1] == yv], "年代札 %s" % yv)
    print("  作品フォルダーは1頁ずつ(1作品フォルダーから1頁まで)。頁ごとの行が作品ごとの印字")

    b = sum(match["B2"][p][0] and not match["B0"][p][0] for p in allp)
    c = sum(match["B0"][p][0] and not match["B2"][p][0] for p in allp)
    m2, m0 = sum(match["B2"][p][0] for p in allp), sum(match["B0"][p][0] for p in allp)
    p = sign_p(b, c)
    d1 = m2 > m0 and p is not None and p < 0.05
    print("\nD1(主): B2 下絵一致 %d 頁 / B0 %d 頁。B2 だけ一致 %d・B0 だけ一致 %d。片側符号検定 p = %s → %s"
          % (m2, m0, b, c, "判定保留(片方だけ一致の頁 0)" if p is None else "%.4f" % p, "通る" if d1 else "落ちる"))
    t = tot["B2"]
    h, pr, au_ = t["下絵 当たり"], t["下絵 予測"], t["下絵 作者"]
    prec = h / pr if pr else None
    miss = 1 - h / au_ if au_ else None
    d2 = prec is not None and miss is not None and miss <= 0.30 and prec >= 0.70
    print("D2: B2 下絵 取りこぼし %s(作者 %d 層)・的中 %s(%d/%d)→ %s"
          % ("判定保留(母数0)" if miss is None else "%.4f" % miss, au_,
             "判定保留(母数0)" if prec is None else "%.4f" % prec, h, pr, "通る" if d2 else "落ちる"))
    print("\n層ごとの的中 / 取りこぼし(20頁を合わせて。棒は B2 の下絵だけ):")
    for a in ARMS:
        for role in ("下絵", "線画"):
            t = tot[a]
            h, pr, A = t[role + " 当たり"], t[role + " 予測"], t[role + " 作者"]
            print("  %s %s 的中 %s(%d/%d)/ 取りこぼし %s(作者 %d)" % (
                a, role, "%.4f" % (h / pr) if pr else "判定保留(母数0)", h, pr,
                "%.4f" % (1 - h / A) if A else "判定保留(母数0)", A))
    print("\n読み:", "D1・D2 通る → 対の作り直しの候補(出すかはユーザー)" if d1 and d2 else
          "D1 通る・D2 落ちる → 残りの頁で B3 を登録" if d1 else "D1 落ちる → フォルダーの規則は B0 を超えない。B3 へ")


if __name__ == "__main__":
    main()
