#!/usr/bin/env python
"""**中身が同じでバイトが違う頁の組 v2 —— どれを残すか(`keep`)と決め手(`kept_by`)**(基盤の依頼
`note_census_content_same_pages_v2_rule_20261212.md`、ユーザーの決定 12-12)。v1 は書き換えない。

規則(順に当てる):
1. **作者の答えが勝つ**(聞き取り 40組、12-11): 「違う頁」→ 組にしない(全頁 keep=1、`kept_by`=作者: 違う頁)/
   「分からない」→ 保留(keep 空、`kept_by`=作者: 分からない)
2. **描けない層の印**(組のどれかの頁で `n_unreadable_nonfolder` > 0)→ 保留(keep 空、`kept_by`=描けない層の印で保留)。画で確かめるまで両方残す。
   **作者が画を見て「同じ頁」と答えた組は保留にせず 3 へ**(作者の答えが規則に勝つ。`kept_by` の頭に「作者: 同じ頁」)
3. それ以外は組にする。**年代札の新しい方**(v1 の `newest_in_group`)。新しい札にバイトの違う頁が2つ以上(v1 の `newest_tie`)なら
   **パスの文字列順で後ろ**(`kept_by`=辞書順。作者は同点 20組で頁を選ばなかった。作者が選んだのではない)
4. 選んだ頁とバイトが同じ頁が組の中に在れば、**写しの組の早い方**(`page_file_copies` の `earliest_in_group`=1)を残す
   (バイト同一の組は古い方のまま、の列と食い違わないため。選んだ中身は同じ)
- 描いた層の数の境は置かない。印字: v1 の 137組 → v2 の決め手ごとの組・頁の数(規律10、前後を名前を付けて)
- 出力(非公開): `data/census_full/content_same_pages_v2_20261212.csv`(v1 の列 + `keep`・`kept_by`・`hearing_item`・`hearing_label`)

    ./venv/bin/python tools/census/content_same_pages_v2_20261212.py
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
V1 = os.path.join(F, "content_same_pages_v1_20261210.csv")
COPIES = os.path.join(F, "page_file_copies_20261123.csv")
HEAR = os.path.join(F, "content_same", "content_same_hearing_20261210.csv")
ANS = os.path.join(F, "content_same", "content_same_hearing_answers_20261211.csv")
OUT = os.path.join(F, "content_same_pages_v2_20261212.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    print("[中身が同じでバイトが違う頁の組 v2(ユーザー 12-12)]")
    v1 = rd(V1)
    cp = {r["page_path"]: r for r in rd(COPIES)}
    ans = {r["item"]: r for r in rd(ANS)}
    g2item = {}
    for r in rd(HEAR):
        g2item.setdefault(r["content_group"], r["item"])
    g = collections.defaultdict(list)
    for r in v1:
        if r["bytes_differ"] == "1":
            g[r["content_group"]].append(r)
    print(f"    v1: バイトの違う頁を含む組 {len(g)} / 頁 {sum(len(v) for v in g.values()):,}(聞き取りに出た組 {sum(k in g2item for k in g)})")
    res, n_copy_shift = {}, 0
    tab = collections.Counter()
    for k, v in g.items():
        it = g2item.get(k)
        lab = ans[it]["label"] if it else ""
        if lab == "違う頁":
            for r in v:
                res[r["page_path"]] = ("1", "作者: 違う頁(組にしない)", it, lab)
            tab["作者: 違う頁(組にしない)"] += 1; continue
        if lab == "分からない":
            for r in v:
                res[r["page_path"]] = ("", "作者: 分からない(保留)", it, lab)
            tab["作者: 分からない(保留)"] += 1; continue
        unr = any(int(r["n_unreadable_nonfolder"] or 0) > 0 for r in v)
        if unr and lab != "同じ頁":
            for r in v:
                res[r["page_path"]] = ("", "描けない層の印で保留", it or "", lab)
            tab["描けない層の印で保留"] += 1; continue
        cand = [r for r in v if r["newest_in_group"] == "1"]
        tie = len({r["f_sha256"] for r in cand}) > 1
        pick = max(cand, key=lambda r: r["page_path"])
        how = "辞書順(年代札で決まらない。作者は同点 20組で頁を選ばなかった)" if tie else "年代札の新しい方"
        if unr:
            how = "作者: 同じ頁(描けない層の印があるが画で確かめた)・" + how
        same = [r for r in v if r["f_sha256"] == pick["f_sha256"]]
        early = [r for r in same if cp.get(r["page_path"], {}).get("earliest_in_group") == "1"]
        kept = early[0] if early else pick
        if kept["page_path"] != pick["page_path"]:
            n_copy_shift += 1
        for r in v:
            res[r["page_path"]] = ("1" if r["page_path"] == kept["page_path"] else "0", how, it or "", lab)
        tab[how] += 1
    print("    v2 の決め手ごとの組: " + " / ".join(f"{a} {b}" for a, b in tab.most_common()))
    kc = collections.Counter(x[0] for x in res.values())
    print(f"    v2 の頁: keep=1 {kc['1']:,} / keep=0 {kc['0']:,} / 保留(空) {kc['']:,}(計 {len(res):,})")
    print(f"    選んだ中身の写しの早い方へ移した組 {n_copy_shift}(バイトは同じ)")
    agree = collections.Counter((x[3], x[0]) for x in res.values() if x[3] and x[3] not in ("違う頁", "分からない"))
    print("    聞き取りの組の頁(作者の答え・keep): " + " / ".join(f"{a}・{b or '保留'} {n}" for (a, b), n in sorted(agree.items())))
    out = []
    for r in v1:
        k, how, it, lab = res.get(r["page_path"], ("", "", "", ""))
        out.append({**r, "keep": k, "kept_by": how, "hearing_item": it, "hearing_label": lab})
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開。バイトの違う組の外の行は keep・kept_by が空)。v1 は書き換えていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
