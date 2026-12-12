#!/usr/bin/env python
"""**ComicStudio(.cpg)の頁のファイルの写しの組**(Track Q の頼み、ユーザーの承認 2026-12-12。.clip 系の `page_file_copies` とは別の表。
ユーザー 12-12: ComicStudio は母集団に入れるが .clip 系と表を分ける)。

材料: 抽出側の納品 `cpg_page_file_hashes_20261212/`(4,852頁・394,028ファイル、頁フォルダーの全ファイルの bytes の sha256)。census はファイルを開いていない。
- 述語: 頁の署名 = 頁フォルダーの (rel_name, sha256) の並び(名前の順)。**署名が同じ頁どうしを1組**とする(バイト同一の写し)
- **頁フォルダーを2頁で共有する頁は組から外す**(1つのフォルダーに .cpg が2つ。署名は同じになるが、写しではなく同じフォルダーを2度数えたもの)。
  列 `excluded_reason` に理由を書き、数を印字する(規律9)
- 参考の印字(列にしない): 名前を無視して sha256 の多重集合だけで比べたときの組の数(名前が違うだけの写しが在るかの見張り)
- **ファイルが同じ = 写し**であって、**ファイルが違う = 別の版**ではない(作業途中の版が在る。12-12 の聞き取り)。どれを採るかは決めない
- 列(.clip 系と同じ形): `cpg_path`・`year_label`(路の年代フォルダーの段)・`copy_group`・`copy_group_size`・`copy_group_years`・
  `earliest_in_group`(組の中で年代札が最も早い頁、同じ札なら路の順で最初。引く段で1頁に畳むための決まった鍵)・`n_files`・`excluded_reason`
- 出力(非公開): `data/census_full/cs_v3/cpg_page_file_copies_v1_20261213.csv`

    ./venv/bin/python tools/census/cpg_page_file_copies_20261213.py
"""
import collections
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "cpg_page_hashes", "cpg_page_file_hashes_20261212")
FILES = os.path.join(D, "cpg_page_file_hashes_files_20261212.csv")
PAGES = os.path.join(D, "cpg_page_file_hashes_pages_20261212.csv")
OUT = os.path.join(ROOT, "data", "census_full", "cs_v3", "cpg_page_file_copies_v1_20261213.csv")


def year(p):
    s = p.split("\\")
    return s[2] if len(s) > 3 else ""


def main() -> int:
    print("[.cpg の頁のファイルの写しの組 v1]")
    pages = list(csv.DictReader(open(PAGES, encoding="utf-8-sig")))
    files = collections.defaultdict(list)
    for r in csv.DictReader(open(FILES, encoding="utf-8-sig")):
        files[r["cpg_path"]].append((r["rel_name"], r["sha256"]))
    assert {p["cpg_path"] for p in pages} == set(files), "頁の表とファイルの表の頁が違う"
    parent = collections.Counter(p["cpg_path"].rsplit("\\", 1)[0] for p in pages)
    excl = {p["cpg_path"] for p in pages if parent[p["cpg_path"].rsplit("\\", 1)[0]] > 1}
    print(f"    頁 {len(pages):,} / ファイル {sum(len(v) for v in files.values()):,}")
    print(f"    外した頁: 頁フォルダーを2頁以上で共有 {len(excl):,}(フォルダー {sum(1 for v in parent.values() if v > 1)})")
    sig, sig_noname = {}, {}
    for p, v in files.items():
        sig[p] = hashlib.sha256("\n".join(f"{a}\t{b}" for a, b in sorted(v)).encode()).hexdigest()
        sig_noname[p] = hashlib.sha256("\n".join(sorted(b for _, b in v)).encode()).hexdigest()
    by = collections.defaultdict(list)
    for p in files:
        if p not in excl:
            by[sig[p]].append((year(p), p))
    gid, n = {}, 0
    for s in sorted(by, key=lambda s: sorted(by[s])[0]):
        if len(by[s]) > 1:
            n += 1
            gid[s] = n
    out = []
    for pg in pages:
        p = pg["cpg_path"]
        if p in excl:
            out.append(dict(cpg_path=p, year_label=year(p), copy_group="", copy_group_size="", copy_group_years="",
                            earliest_in_group="", n_files=pg["n_files"], excluded_reason="頁フォルダーを2頁で共有"))
            continue
        g = by[sig[p]]
        multi = len(g) > 1
        out.append(dict(cpg_path=p, year_label=year(p), copy_group=gid.get(sig[p], ""), copy_group_size=len(g) if multi else 1,
                        copy_group_years=";".join(sorted({x[0] for x in g})) if multi else "",
                        earliest_in_group=int(sorted(g)[0][1] == p) if multi else "", n_files=pg["n_files"], excluded_reason=""))
    inm = sum(len(v) for v in by.values() if len(v) > 1)
    sz = collections.Counter(len(v) for v in by.values() if len(v) > 1)
    cross = sum(1 for v in by.values() if len(v) > 1 and len({x[0] for x in v}) > 1)
    print(f"    組 {n:,}(頁 {inm:,})/ 組の大きさ: " + " / ".join(f"{k} が {v:,}" for k, v in sorted(sz.items())))
    print(f"    組のうち年代札を跨ぐ {cross:,} / 同じ札の中だけ {n - cross:,}。引く段で1頁に畳むと落ちる頁 {inm - n:,}")
    bn = collections.Counter(sig_noname[p] for p in files if p not in excl)
    n2, inm2 = sum(1 for v in bn.values() if v > 1), sum(v for v in bn.values() if v > 1)
    print(f"    参考(列にしない): 名前を無視して sha の多重集合だけで比べると 組 {n2:,}(頁 {inm2:,})。名前の違いだけで組から漏れた頁 {inm2 - inm:,}")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
