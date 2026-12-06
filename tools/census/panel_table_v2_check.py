#!/usr/bin/env python
"""**コマの表 v2 の点検: v1(census が組み直して 0 違いで載せた `panels_v1`)と照らし、足した列の筋を確かめる**
(Track PC の受け渡し `note_pc_census_panel_table_v2_20261205.md`。ユーザー 12-05「ｙ」)。

**census は画を開かない**(条例10)。照らすのは:
- sha: 受け渡しの値と jsonl のバイト
- v1 の列: 鍵(page_path, layer_id, comp_idx)ごとに `panels_v1` と全列。`mask_file` は違ってよい行を
  「`lineart/` で始まる v1 の値の頭に `../` を足したもの」に限り、ほかの違いは食い違いとして数える
- `mask_file` の在りか: 全行、PC の木の根からの相対でファイルが在るか(在るかだけ。開かない)
- 推しの列(`guess`)の門: `guess_params` に書かれた門(pre2023b・area < 1,000,000・縦 > 横・s_text ≥ 0.8354)を
  census が列から当て直し、推しの在る行の集合と比べる。**`s_text` そのものは画から測った値なので組み直せない**(印字する)
- 作者の裁定の列: PC が問うた行の表(画を含まない CSV、PC の木の `results/` の下)と、作者の逐語(PC の作業ログ)から
  census が裁定を当て直し、v2 の `author_ruling`・`ruling_src` と照らす(12-06 に足した)。行は clip・layer_id・bbox で引く

**0 違いのときだけ** `--load` で census の duckdb に `panels_v2` として載せる(v1 は残す)。
"""
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PC = os.path.normpath(os.path.join(ROOT, "..", "lineart-panel-cut"))
TABLE = os.path.join(PC, "data", "pc10", "panel_table_v2_20261205.jsonl")
TABLE_SHA = "e4c2346deceb63eaff04472a22b4e934d7d0d9b2d3feb72da5fbfe69dcc48afd"
OUT_DB = os.path.join(os.path.dirname(db.PATH), "census_panels.duckdb")
GATE_AREA, GATE_T = 1_000_000, 0.8354
# 問うた行の表と、作者の逐語から読んだ裁定(no → 裁定。PC の作業ログの逐語:
#   12-04「20枚ともモノローグ」/ 12-04「10枚ともモノローグではない」/ 12-05「シート１１だけモノローグ」(1〜10 は問うていない)/
#   12-05「４以外すべてモノローグ」)
RULING_LISTS = (
    ("author_20261204_pc06_top20", "results/pc6_top20_tall_20261204/pc6_top20_list.csv", lambda n: "monologue"),
    ("author_20261204_pc07_below_t", "results/pc7_boundary_20261204/pc7_below_t_list.csv", lambda n: "panel"),
    ("author_20261205_pc08_sheet", "results/pc8_review_20261205/pc8_review20_list.csv",
     lambda n: None if n <= 10 else "monologue" if n == 11 else "panel"),
    ("author_20261205_pc09_low20", "results/pc9_text_guess_low20_20261205/pc9_low20_list.csv",
     lambda n: "not_monologue" if n == 4 else "monologue"),
)
ADDED = ("author_ruling", "ruling_src", "guess", "guess_params", "s_text", "n_ink_comp", "score_source", "instrument_v2")


def main() -> int:
    load = "--load" in sys.argv
    print("[コマの表 v2 の点検(Track PC の受け渡し 12-05)]")
    got = hashlib.sha256(open(TABLE, "rb").read()).hexdigest()
    print(f"    jsonl の sha256 {got[:12]}…(受け渡しの値と {'一致' if got == TABLE_SHA else '**違う**'})")
    if got != TABLE_SHA:
        return 1
    T = [json.loads(x) for x in open(TABLE, encoding="utf-8")]
    import duckdb
    con = duckdb.connect(OUT_DB, read_only=True)
    cols = [d[0] for d in con.execute("describe panels_v1").fetchall()]
    V1 = {(r[0], r[1], r[2]): dict(zip(cols, r)) for r in con.execute(f"select {', '.join(cols)} from panels_v1").fetchall()}
    con.close()
    k2 = {(r["page_path"], r["layer_id"], r["comp_idx"]): r for r in T}
    bad, ex_ = collections.Counter(), {}

    def miss(what, key, a, b):
        bad[what] += 1
        ex_.setdefault(what, (key, a, b))

    print(f"    行: v1 {len(V1):,} / v2 {len(T):,} / 鍵の重複 {len(T) - len(k2)}")
    if set(V1) != set(k2):
        miss("鍵の集合", "", len(set(V1) - set(k2)), len(set(k2) - set(V1)))
    extra = [c for c in T[0] if c not in cols]
    print(f"    足した列: {', '.join(extra)}(受け渡しの申告と {'同じ' if set(extra) == set(ADDED) else '**違う**'})")
    if set(extra) != set(ADDED):
        miss("足した列の集合", "", sorted(set(extra) ^ set(ADDED)), "")
    if any(c not in T[0] for c in cols):
        miss("v1 の列が欠けた", "", [c for c in cols if c not in T[0]], "")
    mf_moved = 0
    for key, a in V1.items():
        b = k2.get(key)
        if b is None:
            continue
        for c in cols:
            x, y = a[c], b.get(c)
            if c == "bbox":
                x = list(x) if x is not None else None
            if x == y:
                continue
            if c == "mask_file" and isinstance(x, str) and x.startswith("lineart/") and y == "../" + x:
                mf_moved += 1
                continue
            miss(f"v1 の列 {c}", key, x, y)
    print(f"    `mask_file` の頭に ../ を足した行 {mf_moved:,}(受け渡しの申告 333)")
    nofile = sum(1 for r in T if r["mask_file"] and not os.path.exists(os.path.normpath(os.path.join(PC, r["mask_file"]))))
    nomf = sum(1 for r in T if not r["mask_file"])
    print(f"    PC の木の根からの相対でファイルが無い行 {nofile}(`mask_file` が空の行 {nomf})")
    if nofile:
        miss("mask_file の在りか", "", nofile, "")

    # 推しの門を列から当て直す
    def gate(r):
        x0, y0, x1, y1 = r["bbox"]
        return (r["excluded"] is None and r["era"] == "pre2023b" and r["area"] < GATE_AREA and (y1 - y0) > (x1 - x0)
                and r["s_text"] is not None and r["s_text"] >= GATE_T)
    g_set = {k for k, r in k2.items() if gate(r)}
    p_set = {k for k, r in k2.items() if r["guess"]}
    print(f"    推しの門(列から当て直し){len(g_set)} / 推しの在る行 {len(p_set)}"
          f"({', '.join(f'{a} {b}' for a, b in collections.Counter(r['guess'] for r in T if r['guess']).most_common())})"
          f" / 門だけ {len(g_set - p_set)} / 推しだけ {len(p_set - g_set)}")
    if g_set != p_set:
        miss("推しの門と推しの行", "", sorted(g_set - p_set)[:2], sorted(p_set - g_set)[:2])
    eb = collections.Counter((k2[k]["guess"], k2[k]["n_ink_comp"] == 0) for k in p_set)
    print("    推し × 墨の塊が 0: " + " / ".join(f"{a}・{'0' if b else '1以上'} {n}" for (a, b), n in sorted(eb.items())))
    print(f"    `s_text` は画から測った値で、census は組み直していない(値が在る行 {sum(r['s_text'] is not None for r in T):,}、"
          f"出所 " + " / ".join(f"{a} {b:,}" for a, b in collections.Counter(str(r['score_source']) for r in T).most_common()) + ")")
    odd = [k for k, r in k2.items() if r["excluded"] is None and r["s_text"] is None]
    print(f"    除外の無い行で `s_text` が空 {len(odd)}(PC の答え 12-05: 理由は region_empty_after_shrink。縮めて3画素削ると領域が空)" + (f"(例 層 {odd[0][1]}・塊 {odd[0][2]})" if odd else ""))

    import csv
    want = {}
    by_bbox = {(r["page_path"], r["layer_id"], tuple(r["bbox"])): k for k, r in k2.items()}
    nf = 0
    for src, f, rule in RULING_LISTS:
        for row in csv.DictReader(open(os.path.join(PC, f), encoding="utf-8")):
            v = rule(int(row["no"]))
            if v is None:
                continue
            k = by_bbox.get((row["clip"], int(row["layer_id"]), tuple(json.loads(row["bbox_native"]))))
            if k is None:
                nf += 1; continue
            if k in want and want[k] != (v, src):
                miss("裁定: 同じ行に別の裁定", k, want[k], (v, src))
            want[k] = (v, src)
    have = {k: (r["author_ruling"], r["ruling_src"]) for k, r in k2.items() if r["author_ruling"]}
    agree = sum(have.get(k) == v for k, v in want.items())
    print(f"    裁定の当て直し(問うた行の表 × 作者の逐語): {len(want)} 行(表の行が v2 に引けない {nf})/ v2 と一致 {agree} / "
          f"v2 にだけ在る {len(set(have) - set(want))}")
    if nf or agree != len(want) or set(have) != set(want):
        miss("裁定の当て直し", "", (len(want), agree, nf), len(have))
    ar = collections.Counter(str(r["author_ruling"]) for r in T if r["author_ruling"])
    print("    作者の裁定の列: " +
          " / ".join(f"{a} {b}" for a, b in ar.most_common()) + " / 出所: " +
          " / ".join(f"{a} {b}" for a, b in collections.Counter(r["ruling_src"] for r in T if r["ruling_src"]).most_common()))
    if any((r["author_ruling"] is None) != (r["ruling_src"] is None) for r in T):
        miss("裁定と出所の片方だけ", "", "", "")
    x = collections.Counter((r["guess"], r["author_ruling"]) for r in T if r["guess"] and r["author_ruling"])
    print("    推し × 裁定: " + " / ".join(f"{a} × {b} {n}" for (a, b), n in x.most_common()))

    if bad:
        print(f"    **食い違い {sum(bad.values()):,}**(列ごと):")
        for k, v in bad.most_common():
            print(f"      {v:6,}  {k}   例 {ex_[k]}")
        return 1
    print("    **0 違い**(v1 の全列・mask_file の移し方と在りか・足した列の集合・推しの門・作者の裁定の当て直し)")
    if load:
        con = duckdb.connect(OUT_DB)
        con.execute("create or replace table panels_v2 as select * from read_json_auto(?)", [TABLE])
        con.execute("delete from panels_meta where table_name = 'panels_v2'")
        con.execute("insert into panels_meta select ?, ?, ?, current_timestamp, ?", ["panels_v2", TABLE_SHA, db.SHA256, len(T)])
        n = con.execute("select count(*) from panels_v2").fetchone()[0]
        m = con.execute("select table_name, rows_checked from panels_meta order by table_name").fetchall()
        con.close()
        print(f"    → census の duckdb に載せた: panels_v2 {n:,} 行(panels_v1 は残した)。panels_meta: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
