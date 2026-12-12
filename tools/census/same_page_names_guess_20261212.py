#!/usr/bin/env python
"""**同じ頁の名前の側の推測の列 v1**(ユーザー 12-12: 作者が同じと裁定した頁はバックアップ・販売用の修正版で
本質的に同じファイル、ファイル名・親フォルダーの名前でわかる見込みが高い)。

**推測の列で、作者の札ではない。** 署名の側(中身が同じ頁 v1)とは別の列として出し、混ぜない。画は開かない。
- 母集団: 中身が同じ頁 v1 の表の頁(署名を持つ .clip 7,662頁)。年代フォルダー = `manuscripts` の次の段
- 規則 A: 年代フォルダーの下の路がすべて同じ(大文字小文字を畳む)で、年代フォルダーが違う頁の組
- 規則 B: A でなく、年代フォルダーの下の最初の段(作品のフォルダー)とファイル名が同じ頁の組(親フォルダーの名前が違う。
  年代は同じでも違ってもよい)
- 印字: 規則ごとの組・頁の数と、署名の側との交差(バイト同一 / 中身が同じ v1 / 署名が割れる)。作者の聞き取り 40組での
  規則の当たりと答えの交差(的中と取りこぼし、規律13)。聞き取りの組は署名の側から引いたので、署名が割れる名前の組は試していない
- 出力(非公開): `data/census_full/content_same/same_page_names_guess_v1_20261212.csv`(1行1頁: name_group_a・name_group_b・
  各組の頁の数・年代の数・バイトの種類の数・署名の組の数)

    ./venv/bin/python tools/census/same_page_names_guess_20261212.py
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "content_same")
CS = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
HEAR = os.path.join(D, "content_same_hearing_20261210.csv")
ANS = os.path.join(D, "content_same_hearing_answers_20261211.csv")
OUT = os.path.join(D, "same_page_names_guess_v1_20261212.csv")
PRE = "f:\\manuscripts\\"


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def parts(p):
    q = p.lower()
    if not q.startswith(PRE):
        return None
    return q[len(PRE):].split("\\")


def main() -> int:
    print("[同じ頁の名前の側の推測の列 v1(ユーザー 12-12)]")
    r = rd(CS)
    drop = collections.Counter()
    pp = {}
    for x in r:
        s = parts(x["page_path"])
        if s is None or len(s) < 3:
            drop["路が年代/…/ファイルの形でない"] += 1; continue
        pp[x["page_path"]] = s
    print(f"    頁 {len(r):,}(落とした: {dict(drop) or 0})")
    ka = lambda s: "\\".join(s[1:])
    kb = lambda s: (s[1], s[-1])
    ga, gb = collections.defaultdict(list), collections.defaultdict(list)
    for p, s in pp.items():
        ga[ka(s)].append(p)
    ga = {k: v for k, v in ga.items() if len({pp[p][0] for p in v}) > 1}
    ina = {p for v in ga.values() for p in v}
    for p, s in pp.items():
        gb[kb(s)].append(p)
    # B: 同じ作品のフォルダー・ファイル名で、年代の下の路が2種類以上(A と同じ路だけの組は B にしない)
    gb = {k: v for k, v in gb.items() if len({ka(pp[p]) for p in v}) > 1}
    row = {x["page_path"]: x for x in r}

    def sig_side(v):
        if len({row[p]["f_sha256"] for p in v}) == 1:
            return "バイト同一"
        g = {row[p]["content_group"] or "単独:" + p for p in v}
        return "中身が同じ v1" if len(g) == 1 else ("署名が一部割れる" if len(g) < len(v) else "署名がすべて違う")

    for name, G in (("規則 A(年代の下の路が同じ)", ga), ("規則 B(作品のフォルダーとファイル名が同じ、路は違う)", gb)):
        c = collections.Counter(sig_side(v) for v in G.values())
        print(f"    {name}: 組 {len(G):,} / 頁 {sum(len(v) for v in G.values()):,}。署名の側: "
              + " / ".join(f"{a} {b:,}" for a, b in c.most_common()))
    # 聞き取りの組での当たり
    h, a = rd(HEAR), {x["item"]: x for x in rd(ANS)}
    hg = collections.defaultdict(list)
    for x in h:
        hg[x["item"]].append(x["page_path"])
    tab = collections.Counter()
    for it, v in hg.items():
        ss = [pp.get(p) for p in v]
        if any(s is None for s in ss):
            tab[(a[it]["part"], "路の形でない", a[it]["label"])] += 1; continue
        if len({ka(s) for s in ss}) == 1 and len({s[0] for s in ss}) > 1:
            k = "A"
        elif len({kb(s) for s in ss}) == 1:
            k = "B"
        else:
            k = "どちらでもない"
        tab[(a[it]["part"], k, a[it]["label"])] += 1
    print("    作者の聞き取り 40組(部・規則・答え):")
    for (pt, k, lab), n in sorted(tab.items()):
        print(f"        {pt} {k}: {lab} {n}")
    out = []
    ida = {p: i for i, v in enumerate(sorted(ga.values())) for p in v}
    idb = {p: i for i, v in enumerate(sorted(gb.values())) for p in v}
    va, vb = sorted(ga.values()), sorted(gb.values())
    for x in r:
        p = x["page_path"]
        o = dict(page_path=p, year_label=x["year_label"], content_group=x["content_group"])
        for t, idx, vs in (("a", ida, va), ("b", idb, vb)):
            if p in idx:
                v = vs[idx[p]]
                o.update({f"name_group_{t}": f"n{t}{idx[p]:05d}", f"name_group_{t}_size": len(v),
                          f"name_group_{t}_n_years": len({pp[q][0] for q in v}),
                          f"name_group_{t}_n_bytes": len({row[q]['f_sha256'] for q in v}),
                          f"name_group_{t}_sig_side": sig_side(v)})
            else:
                o.update({f"name_group_{t}": "", f"name_group_{t}_size": "", f"name_group_{t}_n_years": "",
                          f"name_group_{t}_n_bytes": "", f"name_group_{t}_sig_side": ""})
        out.append(o)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開)。推測の列で作者の札ではない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
