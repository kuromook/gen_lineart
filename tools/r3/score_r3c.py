# -*- coding: utf-8 -*-
"""R3c の採点(登録 config/prereg_r3c_page_sets_learned_20261204.md と追補1)。

予測は答えの前に凍らせた r3c_arms_frozen_20261204.csv を読む(sha256 を照合。ここで計算し直さない)。
単位は頁。分からない は層ごとに外して数える。「別の頁・別の版の下絵」はこの頁の下絵の集合に入れない(数は別に印字)。
帰無値(全部「どちらでもない」)を先に印字。
E1: B2 の下絵の集合の一致 > B0、片方だけ一致の頁の片側符号検定 p < 0.05
E2: M1 の下絵の集合の一致 > B2、同
E3: M1 の線画の集合の一致 > B0、同
追補1: 判定は r3c_15 を外した19頁(段2 の学ぶ材料 r3s2_14 と中身が同じ頁)。20頁の値は名前を付けて隣に印字(判定に使わない)
鍵(層 s/n)はここで初めて開く
使い方: ./venv/bin/python tools/r3/score_r3c.py
"""
import collections, csv, hashlib, io, json
from math import comb

V = "data/census/r3c_20261204"
FROZEN = V + "/r3c_arms_frozen_20261204.csv"
FROZEN_SHA = "8b3515eb4689733e55b45a8592ccd5520696f2e56acb33aeb443e47ab7cdb107"
PAGES = V + "/r3c_pages_20261204.csv"
KEY = V + "/r3c_pages_key_20261204.csv"
LAYERS = V + "/r3c_layers_20261204.csv"
ANS = [(V + "/r3c_b1_answers.jsonl", "r3c_b1_20261204"), (V + "/r3c_b2_answers.jsonl", "r3c_b2_20261204")]
S2 = "data/census/r3_stage2_20261201"
S2ANS = [S2 + "/r3_s2b1_answers.jsonl", S2 + "/r3_s2b2_answers.jsonl"]
ARMS = ("B0", "B2", "B2k", "M1")
TWIN = ("r3c_15", "r3s2_14")   # 追補1
AJ = {"sketch": "下絵", "other_sketch": "別の下絵", "line": "線画", "__none__": "なし"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sign_p(b, c):
    """片側: 挑む腕だけ一致 b、相手だけ一致 c。P(X >= b | n = b + c, 1/2)"""
    n = b + c
    if n == 0:
        return None
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n


def read_last(paths, iid=None):
    last = {}
    for p in paths:
        path, want = p if isinstance(p, tuple) else (p, None)
        for l in open(path, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if want:
                    assert r["interview_id"] == want, r
                last[r["item_id"]] = r
    return last


def main():
    s = sha(FROZEN)
    assert s == FROZEN_SHA, ("凍らせた予測が変わっている", s)
    print("凍らせた予測 sha256 %s… 一致" % s[:16])
    pred = collections.defaultdict(dict)
    for r in csv.DictReader(io.open(FROZEN, encoding="utf-8")):
        pred[r["page_id"]][r["layer_id"]] = r
    pages = {r["page_id"]: r for r in csv.DictReader(io.open(PAGES, encoding="utf-8"))}
    key = {r["page_id"]: r["stratum"] for r in csv.DictReader(io.open(KEY, encoding="utf-8"))}
    lname = {(r["page_id"], r["layer_id"]): r["layer_name"] for r in csv.DictReader(io.open(LAYERS, encoding="utf-8"))}
    for path, _ in ANS:
        print("答え", path, sha(path)[:16])
    last = read_last(ANS)

    drop = collections.Counter()
    per, other = {}, {}
    for pid in sorted(pred):
        au, oth = {}, set()
        for lid in pred[pid]:
            v = last["%s:L%s" % (pid, lid)]["value"]
            if v == "__unknown__":
                drop["分からない(層を外す)"] += 1
                continue
            au[lid] = AJ[v]
            if v == "other_sketch":
                oth.add(lid)
        per[pid], other[pid] = au, oth
    assert len(per) == 20, len(per)
    print("候補 %d 層・20頁" % sum(len(p) for p in pred.values()))
    for k, v in sorted(drop.items()):
        print("  外した: %s %d" % (k, v))
    for pid in sorted(per):
        c = last.get(pid + ":page", {}).get("comment", "").strip()
        if c:
            print("  頁の一言", pid, c)
    panels = {pid: last[pid + ":panels"]["value"] for pid in per}

    match = {a: {} for a in ARMS + ("帰無",)}
    tot = {a: collections.Counter() for a in ARMS}
    rows = []
    for pid, au in sorted(per.items()):
        aS = {k for k, v in au.items() if v == "下絵"}
        aL = {k for k, v in au.items() if v == "線画"}
        match["帰無"][pid] = (not aS, not aL)
        line = "%s(層 %s・%s・下絵のコマ %s)候補 %d / 作者 下絵 %d・線画 %d%s" % (
            pid, key[pid], pages[pid]["work_id"].split("_")[1], panels[pid], len(pred[pid]), len(aS), len(aL),
            "・別の下絵 %d" % len(other[pid]) if other[pid] else "")
        for a in ARMS:
            pS = {k for k in au if pred[pid][k][a] == "下絵"}
            pL = {k for k in au if pred[pid][k][a] == "線画"}
            match[a][pid] = (pS == aS, pL == aL)
            for role, P, A in (("下絵", pS, aS), ("線画", pL, aL)):
                tot[a][role + " 当たり"] += len(P & A)
                tot[a][role + " 予測"] += len(P)
                tot[a][role + " 作者"] += len(A)
            line += "\n      %-3s 下絵 %d/%d(予測 %d)%s 線画 %d/%d(予測 %d)%s" % (
                a, len(pS & aS), len(aS), len(pS), "" if pS == aS else " ×", len(pL & aL), len(aL), len(pL), "" if pL == aL else " ×")
        rows.append(line)

    P20 = sorted(per)
    P19 = [p for p in P20 if p != TWIN[0]]

    print("\n帰無値(全部「どちらでもない」と言う腕): 下絵の集合の一致 = 作者の下絵が0層の頁 %d/19(20頁 %d)、線画 %d/19(20頁 %d)" % (
        sum(match["帰無"][p][0] for p in P19), sum(match["帰無"][p][0] for p in P20),
        sum(match["帰無"][p][1] for p in P19), sum(match["帰無"][p][1] for p in P20)))

    print("\n頁ごと(× = 集合が作者と違う):")
    for l in rows:
        print(" ", l)

    def tab(sel, label):
        out = "  %-26s 頁 %2d | 下絵一致" % (label, len(sel))
        out += "".join(" %s %d" % (a, sum(match[a][p][0] for p in sel)) for a in ARMS)
        out += " | 線画一致" + "".join(" %s %d" % (a, sum(match[a][p][1] for p in sel)) for a in ARMS)
        print(out)

    print("\n頁ごとの集合の一致(主は19頁):")
    tab(P19, "19頁(主、r3c_15 を外す)")
    tab(P20, "20頁(名前付き・判定に使わない)")
    for sv in sorted(set(key.values())):
        tab([p for p in P19 if key[p] == sv], "19頁のうち 層 %s" % sv)
    for pv in ("all", "some", "none"):
        sel = [p for p in P19 if panels[p] == pv]
        if sel:
            tab(sel, "19頁のうち 下絵のコマ %s" % pv)
    for yv in sorted({pages[p]["work_id"].split("_")[1] for p in P19}):
        tab([p for p in P19 if pages[p]["work_id"].split("_")[1] == yv], "19頁のうち 年代札 %s" % yv)
    print("  作品フォルダーは1頁ずつ。頁ごとの行が作品ごとの印字")

    def bar(name, chal, base, role, sel):
        i = 0 if role == "下絵" else 1
        b = sum(match[chal][p][i] and not match[base][p][i] for p in sel)
        c = sum(match[base][p][i] and not match[chal][p][i] for p in sel)
        mc, mb = sum(match[chal][p][i] for p in sel), sum(match[base][p][i] for p in sel)
        p = sign_p(b, c)
        ok = mc > mb and p is not None and p < 0.05
        verdict = "判定保留(片方だけ一致の頁 0)" if p is None else ("通る" if ok else "落ちる")
        return ok, "%s %s 一致 %d 頁 / %s %d 頁。%s だけ %d・%s だけ %d。片側符号検定 p = %s → %s" % (
            name, chal, mc, base, mb, chal, b, base, c, "—" if p is None else "%.4f" % p, verdict)

    print("\n棒(主 = 19頁):")
    res = {}
    for name, chal, base, role in (("E1(下絵)", "B2", "B0", "下絵"), ("E2(下絵)", "M1", "B2", "下絵"), ("E3(線画)", "M1", "B0", "線画")):
        ok, txt = bar(name, chal, base, role, P19)
        res[name] = ok
        print(" ", txt)
    print("  20頁で数えた値(名前付き・判定に使わない):")
    for name, chal, base, role in (("E1(下絵)", "B2", "B0", "下絵"), ("E2(下絵)", "M1", "B2", "下絵"), ("E3(線画)", "M1", "B0", "線画")):
        print("   ", bar(name + "・20頁", chal, base, role, P20)[1])

    for label, sel in (("19頁", P19), ("20頁(名前付き)", P20)):
        print("\n層ごとの的中 / 取りこぼし(%s を合わせて。棒なし):" % label)
        T = {a: collections.Counter() for a in ARMS}
        for pid in sel:
            au = per[pid]
            for a in ARMS:
                for role in ("下絵", "線画"):
                    P = {k for k in au if pred[pid][k][a] == role}
                    A = {k for k, v in au.items() if v == role}
                    T[a][role + " 当たり"] += len(P & A)
                    T[a][role + " 予測"] += len(P)
                    T[a][role + " 作者"] += len(A)
        for a in ARMS:
            for role in ("下絵", "線画"):
                h, pr, A = T[a][role + " 当たり"], T[a][role + " 予測"], T[a][role + " 作者"]
                print("  %-3s %s 的中 %s(%d/%d)/ 取りこぼし %s(作者 %d)" % (
                    a, role, "%.4f" % (h / pr) if pr else "判定保留(母数0)", h, pr,
                    "%.4f" % (1 - h / A) if A else "判定保留(母数0)", A))

    print("\nB2k と B2 の差(名前に「描き文字」を含む層を下絵から外した。規律13、20頁):")
    n = collections.Counter()
    for pid in P20:
        for lid, v in per[pid].items():
            if pred[pid][lid]["B2"] == "下絵" and pred[pid][lid]["B2k"] != "下絵":
                n["外した層"] += 1
                n["作者 " + v] += 1
                print("   %s L%s 「%s」 作者 %s" % (pid, lid, lname[(pid, lid)], v))
    if not n:
        print("   外した層 0(この20頁では B2k = B2)")
    else:
        print("   外した %d 層のうち、作者が下絵と言わなかった(外して正しい)%d / 作者が下絵(取りこぼしを作った)%d" % (
            n["外した層"], n["外した層"] - n["作者 下絵"], n["作者 下絵"]))

    print("\n「別の頁・別の版の下絵」と作者が答えた層:")
    k = 0
    for pid in P20:
        for lid in sorted(other[pid], key=int):
            k += 1
            print("   %s L%s 「%s」 下絵と言った腕: %s" % (pid, lid, lname[(pid, lid)],
                  " ".join(a for a in ARMS if pred[pid][lid][a] == "下絵") or "なし"))
    print("   計 %d 層" % k)

    print("\n%s と %s(段2)の層ごとの一致(作者が同じ層を2回答えた。棒なし):" % TWIN)
    s2 = read_last(S2ANS)
    agree, n2, diffs = 0, 0, []
    for lid in sorted(pred[TWIN[0]], key=int):
        a = last["%s:L%s" % (TWIN[0], lid)]["value"]
        b = s2.get("%s:L%s" % (TWIN[1], lid), {}).get("value")
        if b is None:
            diffs.append("L%s 段2 に無い" % lid)
            continue
        n2 += 1
        if a == b:
            agree += 1
        else:
            diffs.append("L%s 段2 %s → R3c %s" % (lid, b, a))
    print("   %d / %d 層で同じ答え" % (agree, n2))
    for d in diffs:
        print("   ", d)

    print("\n読み(主 = 19頁):")
    print("  E1", "通る → フォルダーの規則は B0 を超える(下絵の対の作り直しの候補。出すかはユーザー)" if res["E1(下絵)"] else
          "通らない → 段2 に続き、フォルダーの規則が B0 を超えると示せなかった")
    print("  E2", "通る" if res["E2(下絵)"] else "通らない", "/ E3", "通る" if res["E3(線画)"] else "通らない",
          "→", "学ぶ腕が決定論の規則を超える" if res["E2(下絵)"] and res["E3(線画)"] else
          "30頁の材料では学ぶ腕はまだ超えない(材料を増やすか列を足すかはユーザーと決める)" if not (res["E2(下絵)"] or res["E3(線画)"]) else
          "片方だけ通る(通った側だけを言う)")


if __name__ == "__main__":
    main()
