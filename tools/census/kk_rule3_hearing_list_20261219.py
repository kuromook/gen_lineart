#!/usr/bin/env python
"""**黒消しの規則3 を広げる案の聞き取りの一覧**(ユーザー 2026-12-19「OK」= 作者の札の無い層の聞き取りを Q に頼む)。

候補は `cpg_rule_candidates_20261219.py` と同じ定義: 名前 `レイヤー` 完全一致・.cra・中身がある(読めた・画布の内の画素 > 0)で、
(A) `前面処理` フォルダーと同じ親の直下 / (B) 頁の根の直下。作者の札(census の .cpg の作者の札の表 全部)の在る層を外す。
落とすもの(理由別に印字): 写しの組の遅い方の頁 / 恒久除外の頁。出力は聞く層の一覧(非公開)。

    ./venv/bin/python tools/census/kk_rule3_hearing_list_20261219.py <出力.csv>
"""
import collections, csv, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    L = rd(os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv"))
    idx = {(r["cpg_path"], r["index"]): r for r in L}
    late = {r["cpg_path"] for r in rd(os.path.join(C, "cpg_page_file_copies_v1_20261213.csv"))
            if r["copy_group"] and r["earliest_in_group"] == "0"}
    excl = exclusions.load()
    lab = set()
    for f in glob.glob(os.path.join(C, "author_labels", "*.csv")):
        lab |= {(r["cpg_path"], r["index"]) for r in rd(f)}
    fp = {(r["cpg_path"], r["parent_index"]) for r in L if r["name"] == "前面処理" and r["ext"] == ".clf"}
    out, drop = [], collections.Counter()
    for r in L:
        if r["name"] != "レイヤー" or r["ext"] != ".cra" or r["cra_status"] != "読めた" or r["n_px_canvas"] in ("", "0"):
            continue
        cand = "A_前面処理と同じ親" if (r["cpg_path"], r["parent_index"]) in fp else "B_頁の根の直下" if not r["parent_index"] else None
        if cand is None:
            continue
        k = (r["cpg_path"], r["index"])
        if k in lab:
            drop[(cand, "作者の札が在る")] += 1
        elif r["cpg_path"] in excl:
            drop[(cand, "恒久除外の頁")] += 1
        elif r["cpg_path"] in late:
            drop[(cand, "写しの組の遅い方の頁")] += 1
        else:
            par = idx.get((r["cpg_path"], r["parent_index"]), {}).get("name", "(頁の根)") if r["parent_index"] else "(頁の根)"
            out.append(dict(cpg_path=r["cpg_path"], index=r["index"], file=r["file"], candidate=cand,
                            parent_name=par, year_label=r["cpg_path"].split("\\")[2], n_px_canvas=r["n_px_canvas"],
                            n_black=r["n_black"], n_white=r["n_white"], visible=r["visible"]))
    print("[黒消しの規則3 を広げる案の聞き取りの一覧]")
    for k, v in sorted(drop.items()):
        print(f"    落とした: {k[0]} {k[1]} {v}")
    c = collections.Counter(r["candidate"] for r in out)
    print("    聞く層: " + " / ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" / 計 {len(out)}・頁 {len({r['cpg_path'] for r in out})}")
    print("    年の札: " + " ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r["year_label"] for r in out).items())))
    out.sort(key=lambda r: (r["candidate"], r["cpg_path"], int(r["index"])))
    w = csv.DictWriter(open(sys.argv[1], "w", encoding="utf-8", newline=""), fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
