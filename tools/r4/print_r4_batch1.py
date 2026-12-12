# -*- coding: utf-8 -*-
"""R4 第1便の印字(登録 config/prereg_r4_shade_vs_face_20261210.md、追補1)。走らせる前に commit する。**棒なし・判定なし**(正解ラベル作り)
答え: shade 陰影 / face 面 / mixed 両方 / neither 線・描き文字・効果など / bad_panel コマの切り方がおかしい / 自動の「どれでもない」「分からない」
陰影・面の数から外す: neither・bad_panel・どれでもない・分からない(理由別に印字。規律9)
帰無値(次の登録の多数派の棒の材料): 外した後の「陰影」の割合を 年代・塗りの種類ごとに先に印字
名前付きで分けて印字: 保留の頁の面(s26・s28・s29、追補1)/ PC の入れ子の外側のコマの面(s01・s04・s20)/ PC16 の答え(別の問い)
出力: data/census/r4_20261211/r4_batch1_print_20261212.txt
"""
import collections, csv, hashlib, json

D = "data/census/r4_20261211"
ANS = D + "/r4_answers.jsonl"
LIST = D + "/r4_faces_batch1.csv"
LIST_SHA = "1cfeb72258aa07433cb9a0f9db3475e2a1799f19183a131faedac04a37bd73cf"
PC_ANS = "../lineart-panel-cut/data/pc16/pc16_answers.jsonl"
PC_LIST = "../lineart-panel-cut/data/pc16/check/pc16_check_list.csv"
HELD = {"s26", "s28", "s29"}
NESTED = {"s01", "s04", "s20"}
NAME = {"shade": "陰影", "face": "面", "mixed": "両方", "neither": "線・描き文字・効果など", "bad_panel": "コマの切り方がおかしい"}
KEEP = {"shade", "face", "mixed"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def nm(v):
    return NAME.get(v, v)


def main():
    assert sha(LIST) == LIST_SHA
    print("答え sha256:", sha(ANS))
    faces = {r["id"]: r for r in csv.DictReader(open(LIST, encoding="utf-8"))}
    last = {}
    for l in open(ANS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            assert r["interview_id"] == "r4_shade_vs_face_20261211"
            last[r["item_id"]] = r
    assert set(last) == set(faces), "答えがそろっていない"
    raw = collections.Counter(nm(r["value"]) for r in last.values())
    print("面 %d・答えの内訳: %s" % (len(last), dict(raw)))
    cm = {k: r["comment"] for k, r in sorted(last.items()) if r.get("comment", "").strip()}
    print("一言:", cm or "なし")

    L, drop = [], collections.Counter()
    for k in sorted(faces):
        v = last[k]["value"]
        if v not in KEEP:
            drop[nm(v)] += 1
            continue
        L.append(dict(id=k, v=v, era=faces[k]["era"], kind=faces[k]["fill_kind"], work=faces[k]["work"]))
    print("陰影・面の数から外した(理由別):", dict(drop) or "なし")

    print("\n## 帰無値(先に印字): 数えた面のうち「陰影」の割合")
    for nmk, key in (("全体", lambda o: "全体"), ("年代", lambda o: o["era"]), ("塗りの種類", lambda o: o["kind"]),
                     ("年代×種類", lambda o: (o["era"], o["kind"]))):
        g = collections.defaultdict(list)
        for o in L:
            g[key(o)].append(o)
        for kk, os_ in sorted(g.items(), key=str):
            c = collections.Counter(nm(o["v"]) for o in os_)
            print("  %s %s: n %d・陰影 %d (%.3f)・面 %d・両方 %d / 多数派 %s" % (
                nmk, kk, len(os_), c["陰影"], c["陰影"] / len(os_), c["面"], c["両方"], c.most_common(1)[0][0]))

    print("\n## 作品ごと(数だけ)")
    g = collections.defaultdict(collections.Counter)
    for k in sorted(faces):
        g[faces[k]["work"]][nm(last[k]["value"])] += 1
    for w, c in sorted(g.items()):
        print("  %s %s" % (w, dict(c)))

    print("\n## 名前付きで分けて")
    for title, S in (("保留の頁の面(追補1)", HELD), ("PC の入れ子の外側のコマの面(既知の形)", NESTED)):
        print("  %s: %s" % (title, {k: nm(last[k]["value"]) for k in sorted(S)}))
    bad = [k for k in sorted(faces) if last[k]["value"] == "bad_panel"]
    print("  「コマの切り方がおかしい」(panel-cut・census に返す): %s" % [(k, faces[k]["pc_page_id"], faces[k]["panel_layer_id"],
                                                                 "入れ子の外側" if k in NESTED else "") for k in bad])
    L2 = [o for o in L if o["id"] not in HELD]
    c = collections.Counter(nm(o["v"]) for o in L2)
    print("  保留の頁の面を除いた数(名前付き): n %d %s" % (len(L2), dict(c)))

    print("\n## 隣に: PC16 の答え(別の問い「1つの面を過不足なく」。R のラベルに混ぜない)")
    pl = {}
    for l in open(PC_ANS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            pl[r["item_id"]] = r
    pk = {r["id"]: r for r in csv.DictReader(open(PC_LIST, encoding="utf-8"))}
    c = collections.Counter((pk[k]["kind"], r["value"], r.get("comment", "")) for k, r in pl.items() if k in pk)
    for kk, v in sorted(c.items()):
        print("  %s %s %s: %d" % (kk[0], kk[1], kk[2], v))


if __name__ == "__main__":
    main()
