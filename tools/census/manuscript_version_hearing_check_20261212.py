#!/usr/bin/env python
"""**どれが原稿データか —— 作者の答え 30組を機械の目印と照らす**(規律13: 目印を使う前に的中と取りこぼしを印字する)。

材料: census の聞き取りの表(`manuscript_version_hearing_20261212.csv`、頁ごとの marks・stratum)と、LS が返した作者の答え
(`manuscript_version/manuscript_version_hearing_answers_20261212.csv`、組ごとに最後の答え)。答えの sha は LS の `.sha256` で照らしてある。

印字:
- 答えの種別 × 層(S1 画布が違う / S2 描いた層の数が違う / S3 どちらも同じ)
- 頁を選んだ組で、3つの推しの当たり・外れ・決まらない(推しが1頁に絞れない)を数える。白紙に近い頁を含む組と含まない組を分けて書く
  - 推し 1「目印の無い頁」: 目印(画布が小さい・描いた層が少ない)の無い頁がちょうど1つならそれ
  - 推し 2「年代札の新しい頁」: 年代札が最大の頁がちょうど1つならそれ
  - 推し 3「描いた層の多い頁」: 描いた層の数が最大の頁がちょうど1つならそれ
- 「どれも同じ」「違う頁」「分からない」の組に、目印の付いた頁がいくつ在ったか(目印が「違う」を言うなら、同じの組では外れ)
- 組ごとの1行(item・層・答え・選んだ頁・頁ごとの目印・白紙)。出力(非公開): `data/census_full/manuscript_version/manuscript_version_marks_check_20261212.csv`

    ./venv/bin/python tools/census/manuscript_version_hearing_check_20261212.py
"""
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
TAB = os.path.join(F, "content_same", "manuscript_version_hearing_20261212.csv")
ANS = os.path.join(F, "manuscript_version", "manuscript_version_hearing_answers_20261212.csv")
OUT = os.path.join(F, "manuscript_version", "manuscript_version_marks_check_20261212.csv")
KIND = {"same": "どれも同じ", "different": "違う頁", "__unknown__": "分からない"}


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def only(pages, key):
    m = max(key(p) for p in pages)
    top = [p for p in pages if key(p) == m]
    return top[0]["show"] if len(top) == 1 else None


def main() -> int:
    print("[どれが原稿データか —— 作者の答えと機械の目印]")
    tab = collections.defaultdict(list)
    for r in rd(TAB):
        tab[r["item"]].append(r)
    ans = {r["item"]: r for r in rd(ANS)}
    assert set(ans) == set(tab), "答えと表の組が違う"
    print(f"    組 {len(ans)} / 頁 {sum(len(v) for v in tab.values())}")
    kt = collections.Counter((tab[i][0]["stratum"], KIND.get(a["value"], "頁を選んだ")) for i, a in ans.items())
    for st in sorted({k[0] for k in kt}):
        print(f"    {st}: " + " / ".join(f"{k} {kt[(st, k)]}" for k in ("頁を選んだ", "どれも同じ", "違う頁", "分からない") if kt[(st, k)]))
    preds = {
        "目印の無い頁": lambda pages: (lambda u: u[0]["show"] if len(u) == 1 else None)([p for p in pages if not p["marks"]]),
        "年代札の新しい頁": lambda pages: only(pages, lambda p: p["year_label"]),
        "描いた層の多い頁": lambda pages: only(pages, lambda p: int(p["n_drawn_layers"])),
    }
    res = collections.Counter()
    out = []
    for i in sorted(ans):
        a, pages = ans[i], tab[i]
        blank = set(a["pages_blank"])
        side = "白紙に近い頁を含む" if blank else "白紙を含まない"
        row = dict(item=i, stratum=pages[0]["stratum"], answer=KIND.get(a["value"], "頁" + a["value"]),
                   pages_blank=a["pages_blank"], marks=" | ".join(f"{p['show']}:{p['marks'] or '-'}" for p in pages))
        for name, f in preds.items():
            g = f(pages)
            if a["value"] in KIND:
                v = ""
            else:
                v = "決まらない" if g is None else ("当たり" if g == a["value"] else "外れ")
                res[(name, side, v)] += 1
            row[name] = f"{g or '-'}{'(' + v + ')' if v else ''}"
        out.append(row)
    print("    頁を選んだ組の推し(当たり / 外れ / 決まらない):")
    for name in preds:
        for side in ("白紙に近い頁を含む", "白紙を含まない"):
            n = sum(res[(name, side, v)] for v in ("当たり", "外れ", "決まらない"))
            print(f"      {name} × {side}({n}組): 当たり {res[(name, side, '当たり')]} / 外れ {res[(name, side, '外れ')]} / 決まらない {res[(name, side, '決まらない')]}")
    oth = collections.Counter((KIND[a["value"]], any(p["marks"] for p in tab[i])) for i, a in ans.items() if a["value"] in KIND)
    print("    頁を選ばなかった組で、目印の付いた頁が在る組: " + " / ".join(
        f"{k} {oth[(k, True)]}/{oth[(k, True)] + oth[(k, False)]}" for k in ("どれも同じ", "違う頁", "分からない")))
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
