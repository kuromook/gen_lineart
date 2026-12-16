#!/usr/bin/env python
"""**PC21 の bakugi の残り 554頁の画の発注の一覧を作り、PC の頁の一覧を census の表と照らす**(panel-cut の頼み
`note_pc_census_bakugi_rest_554_order_20261216.md`、PC21 追補10)。形は 12-13・12-15 の便と同じ: 頁 1行 + 画のある層。
棒の 20頁の器具 `pc21_bar_order_20261215.py` の写しで、点検を残りの頁に合わせた。

点検(食い違いは止まる): 一覧の sha256 / 頁の重複 / .clip / 恒久除外 0 / パスに `\\bakugi` /
PC の区分(`copy_class`)が census の表から引いた区分と同じ / 残す 594頁に入る / 開発の 20頁・棒の 20頁と重ならない /
**残す 594頁 − 40頁 とちょうど同じ集合** / 年代(2023b より前・以降)342・212。
層: census の画素の表から。落とすもの(規律9、数を印字): フォルダー / 1画素も描かれていない。
`前の走行で描けなかった` は試してもらう(12-13 の便と同じ)。`hidden` = 自身か祖先が非表示。

    ./venv/bin/python tools/census/pc21_rest_order_20261216.py <PC の頁の一覧.csv> <出力.csv>
"""
import collections
import csv
import hashlib
import ntpath
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
PX = os.path.join(F, "full_clip_pixels_layers_merged.csv")
CS2 = os.path.join(F, "content_same_pages_v2_20261212.csv")
COPIES = os.path.join(F, "page_file_copies_20261123.csv")
FIRST = os.path.join(ROOT, "outbox", "pc21_bakugi_images_order_20261213.csv")
BAR = os.path.join(ROOT, "outbox", "pc21_bakugi_bar_images_order_20261215.csv")
SHA = "5b1715b67eec52e3ebdf957ecf872f48e19a1844ba8f5a0e941492327b487c5a"


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def t(v):
    return v in ("True", "1")


def main() -> int:
    src, out = sys.argv[1], sys.argv[2]
    print(f"[PC21 の bakugi の残り 554頁の発注: {os.path.basename(src)}]")
    bad = collections.Counter()
    h = hashlib.sha256(open(src, "rb").read()).hexdigest()
    print(f"    sha256 {h[:16]}…(頼みの値と{'同じ' if h == SHA else '違う'})")
    bad["一覧の sha256 が頼みと違う"] += h != SHA
    o = rd(src)
    pages = [r["page_path"] for r in o]
    bad["頁の重複"] += len(pages) - len(set(pages))
    bad["頁が .clip でない"] += sum(not p.lower().endswith(".clip") for p in pages)
    excl = exclusions.load()
    bad["恒久除外の頁"] += sum(p in excl for p in pages)
    bad["パスに \\bakugi が無い"] += sum("\\bakugi" not in p for p in pages)

    cs = {r["page_path"]: r for r in rd(CS2) if "\\bakugi" in r["page_path"]}
    cp = {r["page_path"]: r for r in rd(COPIES)}

    def klass(p):
        x, c = cp.get(p, {}), cs[p]
        if c["keep"] == "1":
            return "keep1"
        if c["keep"] == "0":
            return "keep0"
        if c["kept_by"].startswith("描けない層の印で保留"):
            return "hold"
        if not x.get("copy_group"):
            return "out"
        return "copy_old" if x["earliest_in_group"] == "1" else "copy_late"

    pop = collections.Counter(klass(p) for p in cs)
    print(f"    母集団(パスに \\bakugi の .clip、中身が同じ頁 v2 の行): {len(cs):,} / 区分 "
          + " ".join(f"{k} {v:,}" for k, v in sorted(pop.items())))
    keep = {p for p in cs if klass(p) in ("out", "copy_old", "keep1")}
    print(f"    残す(組の外 + 写しの古い方 + keep=1): {len(keep):,}")
    bad["残す頁の数が 594 でない"] += len(keep) != 594
    first = {r["page_path"] for r in rd(FIRST) if r["kind"] == "page"}
    bar = {r["page_path"] for r in rd(BAR) if r["kind"] == "page"}
    bad["開発の 20頁と重なる"] += sum(p in first for p in pages)
    bad["棒の 20頁と重なる"] += sum(p in bar for p in pages)
    rest = keep - first - bar
    print(f"    残す 594 − 開発 {len(first & keep)} − 棒 {len(bar & keep)} = {len(rest)}")
    bad["残す−40頁 に在って一覧に無い"] += len(rest - set(pages))
    bad["残す 594頁に入らない"] += sum(p not in keep for p in pages)
    bad["区分が census と違う"] += sum(p in cs and klass(p) != r["copy_class"] for p, r in zip(pages, o))
    fold = collections.Counter(ntpath.dirname(p) for p in pages)
    year = lambda p: p.split("\\")[2]
    era = collections.Counter("later" if year(p) >= "2023b" else "earlier" for p in pages)
    bad["年代が 342・212 でない"] += era != collections.Counter(earlier=342, later=212)
    bad["年代の列が census の年と違う"] += sum(("later" if year(p) >= "2023b" else "earlier") != r["era"] for p, r in zip(pages, o))
    print(f"    頁 {len(pages)} / フォルダー {len(fold)} / 年代 " + " ".join(f"{k} {v}" for k, v in sorted(era.items()))
          + " / 区分 " + " ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r['copy_class'] for r in o).items())))

    need = set(pages)
    px = collections.defaultdict(list)
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        if r["page_path"] in need:
            px[r["page_path"]].append(r)
    bad["画素の表に無い頁"] += len(need - set(px))
    drop, kinds, rows = collections.Counter(), collections.Counter(), []
    for r in o:
        p = r["page_path"]
        rows.append(dict(q=r["id"], kind="page", page_path=p, layer_id="", prior_status="", n_px_a_gt0="", hidden=""))
        for x in sorted(px[p], key=lambda x: int(x["layer_id"])):
            if x["render_error"] == "フォルダー":
                drop["フォルダー"] += 1
                continue
            if x["render_status"] == "1画素も描かれていない":
                drop["画素 0"] += 1
                continue
            st = "描いた" if x["render_status"] == "描いた" else "前の走行で描けなかった"
            if st == "描いた" and int(x["n_px_a_gt0"] or 0) == 0:
                drop["描いたが画素 0"] += 1
                continue
            kinds[(st, x["render_error"])] += 1
            rows.append(dict(q=r["id"], kind="layer", page_path=p, layer_id=x["layer_id"], prior_status=st,
                             n_px_a_gt0=x["n_px_a_gt0"] if st == "描いた" else "",
                             hidden=int(not (t(x["self_shown"]) and t(x["ancestors_shown"])))))
    nl = sum(r["kind"] == "layer" for r in rows)
    print(f"    層 {nl}(" + " / ".join(f"{s}{'(' + e + ')' if e else ''} {v}" for (s, e), v in kinds.items()) + ")")
    print("    落とした: " + " / ".join(f"{k} {v}" for k, v in drop.most_common()))
    print(f"    非表示(自身か祖先) {sum(r['hidden'] == 1 for r in rows)}")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 閉じた後に sha を取る(12-16 の R4p の便で、閉じる前に取って値を誤った)
    print(f"    → {out}({len(rows)} 行、sha256 {hashlib.sha256(open(out, 'rb').read()).hexdigest()})")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    print("    0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
