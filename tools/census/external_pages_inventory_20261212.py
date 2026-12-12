#!/usr/bin/env python
"""**census の母集団の外にある原稿のファイルの台帳 v1**(ユーザー 12-12「HKRと戦国アリスの情報をcensus に登録するよう連絡して」、
Track PC の依頼 `note_pc_census_register_hkr_sengokualice_20261212.md`)。

**母集団(9,653頁、.clip・.lip)には入れない**(母集団は作者の決定。入れるかは別に聞く)。別の表として置くだけ。
**2作品とも ComicStudio の表(cs_v3)に .cpg で在る**(PC の訂正 12-12)。ここのファイルとの版の対応は決めない(作者に聞く)。
**画素は読まない** —— ファイルの大きさ・sha256 と、ファイルの頭(PSD の 26 バイトの頭・PNG の IHDR)の幅・高さ・色の段だけ。
- 在りか: 別の作業木 `~/code/extract4game/data/`(git の外)。Windows 側の .clip(56、在りかは extract セッションの言)は見ていない
- 印字: 集合ごとのファイルの数・大きさの計・幅 × 高さ・色の段の種類、集合の中と間の sha256 の重なり、census の構造 DB の頁の sha との重なり、
  集合の間で番号がそろうか(版の対応は名前で決めない。作者に聞く —— ここでは数えるだけ)
- 出力(非公開): `data/census_full/external/external_pages_v1_20261212.csv`(1行1ファイル)

    ./venv/bin/python tools/census/external_pages_inventory_20261212.py
"""
import collections
import csv
import hashlib
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT = os.path.expanduser("~/code/extract4game/data")
# (集合の名, 作品の札(公開物には出さない), 在りか, 中身の言(PC の表から))
SETS = [
    ("w1_web_psd", "HKR", "psd/HKR", "Web 用の PSD"),
    ("w1_web_png", "HKR", "HKR", "Web 用の PSD を変換した PNG(prep_psd.py)"),
    ("w1_cs_png_full", "HKR", "raw/HKR2010_cs", "ComicStudio 原稿から書き出した PNG 原寸・写植なし"),
    ("w1_cs_png_third", "HKR", "HKR2010", "ComicStudio 原稿の PNG 1/3"),
    ("w2_psd", "sengokuAlice", "psd/sengokuAlice", "PSD"),
    ("w2_png_third", "sengokuAlice", "sengokuAlice", "PSD の PNG 1/3"),
]
OUT = os.path.join(ROOT, "data", "census_full", "external", "external_pages_v1_20261212.csv")
CS3 = os.path.join(ROOT, "data", "census_full", "cs_v3", "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")


def head(p):
    with open(p, "rb") as fh:
        b = fh.read(33)
    if b[:4] == b"8BPS":  # PSD: sig4 ver2 res6 ch2 h4 w4 depth2 mode2
        ch, h, w, dep, mode = struct.unpack(">H I I H H", b[12:26])
        return w, h, f"psd ch{ch} {dep}bit mode{mode}"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        w, h, dep, ct = struct.unpack(">I I B B", b[16:26])
        return w, h, f"png {dep}bit ct{ct}"
    return "", "", "頭が読めない"


def main() -> int:
    print("[母集団の外の原稿のファイルの台帳 v1(ユーザー 12-12)]")
    rows, drop = [], collections.Counter()
    for sid, work, rel, what in SETS:
        d = os.path.join(EXT, rel)
        if not os.path.isdir(d):
            drop[f"{sid} の在りかが無い"] += 1; continue
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if not os.path.isfile(p):
                drop["ファイルでない"] += 1; continue
            w, h, kind = head(p)
            m = re.findall(r"\d+", n)
            rows.append(dict(set_id=sid, work=work, what=what, file=n, num=int(m[-1]) if m else "", bytes=os.path.getsize(p),
                             sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), w=w, h=h, kind=kind))
    print(f"    ファイル {len(rows)}。落とした: {dict(drop) or 0}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["set_id"]].append(r)
    for sid, v in by.items():
        sz = collections.Counter(f"{r['w']}x{r['h']}" for r in v)
        print(f"    {sid}: {len(v)} / {sum(r['bytes'] for r in v) / 2**20:,.0f}MB / 番号 {min(r['num'] for r in v)}〜{max(r['num'] for r in v)}"
              f" / 大きさ {dict(sz.most_common(3))}{'…' if len(sz) > 3 else ''} / {dict(collections.Counter(r['kind'] for r in v))}"
              f" / 集合の中の sha の重なり {len(v) - len({r['sha256'] for r in v})}")
    shas = collections.defaultdict(set)
    for r in rows:
        shas[r["sha256"]].add(r["set_id"])
    print(f"    集合の間で sha が同じファイル: {sum(len(s) > 1 for s in shas.values())}")
    con = db.connect()
    dbs = {x[0] for x in con.execute("select f_sha256 from file_hashes").fetchall()}
    exts = collections.Counter(os.path.splitext(x[0])[1].lower() for x in con.execute("select page_path from file_hashes").fetchall())
    hit = sum(r["sha256"] in dbs for r in rows)
    print(f"    構造 DB の file_hashes: {len(dbs):,} 種の sha(拡張子 {dict(exts)})")
    print(f"    構造 DB の頁と sha が同じファイル: {hit}")
    # ComicStudio の表(cs_v3、.cpg)の側(PC の訂正 12-12: 2作品とも .cpg で在る)。路の作品のフォルダーで引くだけ —— 版の対応は決めない
    cs = collections.defaultdict(set)
    for r in csv.DictReader(open(CS3, encoding="utf-8-sig")):
        p = r["cpg_path"]
        for work, key in (("HKR", "\\hkr"), ("sengokuAlice", "\\戦国アリス\\")):
            if key in p.lower():
                cs[(work, "\\".join(p.split("\\")[2:4]))].add(p)
    for (work, f), v in sorted(cs.items()):
        print(f"    ComicStudio の表(cs_v3)の .cpg: {work} {f} {len(v)} 頁")
    for a, b in (("w1_web_psd", "w1_web_png"), ("w1_cs_png_full", "w1_cs_png_third"), ("w1_web_psd", "w1_cs_png_full"), ("w2_psd", "w2_png_third")):
        na, nb = {r["num"] for r in by[a]}, {r["num"] for r in by[b]}
        print(f"    番号: {a} {len(na)} / {b} {len(nb)} / 両方 {len(na & nb)}(番号がそろうことは同じ頁を意味しない)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"    → {OUT}({len(rows)} 行、非公開)。母集団には入れていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
