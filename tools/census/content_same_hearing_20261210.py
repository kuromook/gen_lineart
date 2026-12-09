#!/usr/bin/env python
"""**中身が同じ頁 v1 の作者の聞き取りの試し**(基盤の依頼 `note_census_content_same_pages_hearing_20261210.md`、
ユーザー 12-10: 薄い署名の門 →「作者に20組で問う」/ 札で新しい方が決まらない組 →「作者に問う」(辞書順では決めない))。

母集団: `content_same_pages_v1_20261210.csv` のバイトが違う頁を含む組(137)。恒久除外の頁(ポートフォリオの8頁を含む)を持つ組は落とす。
**(2) 同点の試し**(先に引く): 札で新しい方が決まらない組(`newest_tie`)のうち、描いた層 5 以上の 12組を全部
(R3c の組を含むことを確かめる)+ 5 未満(候補 4頁以下の組だけ。初回の走行で 19頁の組が出たので足した門)から `random.Random(10)` で足して 20組。候補 = 最も後ろの札の頁を相異なるバイトごとに1頁
(同じバイトの中は辞書順で先の頁)。問い「どちらを使うか」(10-26 の版の聞き取りと同じ形)
**(1) 門の試し 20組**(同点の試しに入れた組を除く): 描いた層の数(`n_drawn_layers`)の境 5 の前後から、層の数ごとに決めた数を
`random.Random(11)` で引く。見せる頁 = 組の中で札の最も早い頁と最も遅い頁(バイトが違う2頁。同じ札の中は辞書順)。
問い「この組は同じ頁か(片方を残してよいか)」。`n_unreadable_nonfolder` > 0 の組は落とさず印を付ける
**層の数ごとの割り当ては数える前に決めた**(下の QUOTA)。足りなければ足りないまま印字する。

画は census が開かない。画の発注(頁の合成画)は一覧を作るだけで、送るのはユーザーの承認の後。作者に渡すのも承認の後。

出力(非公開): `data/census_full/content_same/content_same_hearing_20261210.csv`(行 = 組、見せる頁と印)/
`outbox/content_same_hearing_images_order_20261210.csv`(頁の合成画の発注の一覧、Q の便と同じ列)

    ./venv/bin/python tools/census/content_same_hearing_20261210.py
"""
import collections
import csv
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
OUT_D = os.path.join(ROOT, "data", "census_full", "content_same")
OUT = os.path.join(OUT_D, "content_same_hearing_20261210.csv")
ORDER = os.path.join(ROOT, "outbox", "content_same_hearing_images_order_20261210.csv")
R3C = (r"F:\manuscripts\2018\toramusume1\illust20172.clip", r"F:\manuscripts\2018\toramusume2\2\page0003.clip")
QUOTA = [((1, 1), 2), ((2, 2), 2), ((3, 3), 3), ((4, 4), 3), ((5, 5), 3), ((6, 6), 2), ((7, 7), 2), ((8, 9), 2), ((10, 13), 1)]
TIE_N = 20
MAX_CAND = 4   # 同点の 5 未満から足す組の候補の頁の上限(1問に並べる頁)。12-10、初回の走行で 19頁の組が出たのを見て足した


def tk(y):
    m = re.fullmatch(r"(\d{4})([a-z]?)", y)
    return (int(m.group(1)), m.group(2))


def main() -> int:
    print("[中身が同じ頁 v1: 作者の聞き取りの試し(基盤の依頼 12-10)]")
    excl = exclusions.load()
    rows = list(csv.DictReader(open(IN, encoding="utf-8")))
    g = collections.defaultdict(list)
    for r in rows:
        if r["bytes_differ"] == "1":
            g[r["content_group"]].append(r)
    drop = sum(any(x["page_path"] in excl for x in v) for v in g.values())
    G = {k: sorted(v, key=lambda x: (tk(x["year_label"]), x["page_path"])) for k, v in g.items()
         if not any(x["page_path"] in excl for x in v)}
    print(f"    バイトが違う組 {len(g)} / 恒久除外の頁を持つ組を落とした {drop} → {len(G)}")
    nd = lambda k: int(G[k][0]["n_drawn_layers"])
    out = []

    # (2) 同点
    tie = sorted(k for k in G if G[k][0]["newest_tie"] == "1")
    thick = [k for k in tie if nd(k) >= 5]
    ncand = lambda k: len({x["f_sha256"] for x in G[k] if tk(x["year_label"]) == max(tk(y["year_label"]) for y in G[k])})
    thin_all = [k for k in tie if nd(k) < 5]
    thin = [k for k in thin_all if ncand(k) <= MAX_CAND]
    print(f"    同点の 5 未満のうち候補が {MAX_CAND} 頁を超える組 {len(thin_all) - len(thin)} は足しの母集団から外す(1問に収まらない)")
    r3c = {G[k][0]["content_group"] for k in G for x in G[k] if x["page_path"] in R3C}
    print(f"    同点の組 {len(tie)}(描いた層 5 以上 {len(thick)} / 5 未満 {len(thin)})。R3c の組 {sorted(r3c)} が 5 以上に在る: {r3c <= set(thick)}")
    if not r3c <= set(thick):
        return 1
    rnd = random.Random(10)
    thin_s = thin[:]
    rnd.shuffle(thin_s)
    pick2 = thick + thin_s[:max(0, TIE_N - len(thick))]
    for j, k in enumerate(pick2, 1):
        v = G[k]
        top = max(tk(x["year_label"]) for x in v)
        cands, seen = [], set()
        for x in v:
            if tk(x["year_label"]) == top and x["f_sha256"] not in seen:
                seen.add(x["f_sha256"]); cands.append(x)
        for c, x in zip("abcdefghijklmnopqrstuvwxyz", cands):
            out.append(dict(item=f"cs_t{j:02d}", part="同点", question="どちらを使うか", content_group=k, show=c,
                            page_path=x["page_path"], year_label=x["year_label"], f_sha256=x["f_sha256"],
                            n_drawn_layers=nd(k), n_unreadable_nonfolder=x["n_unreadable_nonfolder"],
                            group_pages=len(v), group_n_bytes=v[0]["content_group_n_bytes"], is_r3c=int(k in r3c)))
    nc = collections.Counter(len({x["f_sha256"] for x in G[k] if tk(x["year_label"]) == max(tk(y["year_label"]) for y in G[k])}) for k in pick2)
    print(f"    (2) 同点の試し {len(pick2)} 組(5 以上 {len(thick)}・5 未満 {len(pick2) - len(thick)})。候補の頁の数ごと: "
          + " / ".join(f"{a}頁 {b}組" for a, b in sorted(nc.items())))

    # (1) 門
    rest = sorted(k for k in G if k not in set(pick2))
    rnd = random.Random(11)
    got = collections.Counter()
    j = 0
    for (lo, hi), n in QUOTA:
        pool = [k for k in rest if lo <= nd(k) <= hi]
        rnd.shuffle(pool)
        for k in pool[:n]:
            j += 1
            v = G[k]
            a = v[0]
            b = next(x for x in reversed(v) if x["f_sha256"] != a["f_sha256"])
            for c, x in (("a", a), ("b", b)):
                out.append(dict(item=f"cs_g{j:02d}", part="門", question="同じ頁か(片方を残してよいか)", content_group=k, show=c,
                                page_path=x["page_path"], year_label=x["year_label"], f_sha256=x["f_sha256"],
                                n_drawn_layers=nd(k), n_unreadable_nonfolder=x["n_unreadable_nonfolder"],
                                group_pages=len(v), group_n_bytes=v[0]["content_group_n_bytes"], is_r3c=0))
        got[(lo, hi)] = (min(n, len(pool)), len(pool))
    print("    (1) 門の試し(描いた層の数: 引いた / 母集団): " + " / ".join(
        f"{lo}{'' if lo == hi else f'〜{hi}'} {a}/{b}" for (lo, hi), (a, b) in got.items()) + f" → {j} 組")
    unr = sorted({r["item"] for r in out if int(r["n_unreadable_nonfolder"]) > 0})
    print(f"    フォルダーでないのに描けなかった層を持つ頁を含む行(落とさず印): {len(unr)} 組 {unr}")
    print(f"    年をまたぐ門の組 {sum(1 for i in {r['item'] for r in out if r['part'] == '門'} if len({r['year_label'] for r in out if r['item'] == i}) > 1)}")
    pages = list(dict.fromkeys(r["page_path"] for r in out))
    print(f"    見せる頁 {len(out)} 行 / 相異なる頁 {len(pages)}")
    os.makedirs(OUT_D, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    with open(ORDER, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(["q", "kind", "page_path", "layer_id", "rank_above_paper"])
        for r in out:
            w.writerow([f"{r['item']}_{r['show']}", "page", r["page_path"], "", ""])
    print(f"    → {OUT} / {ORDER}({len(out)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
