#!/usr/bin/env python
"""**.cpg の層の発注の一覧を census の ComicStudio の層の表(cs_v3 v2)と LS の a 札 v4 に照らす**(Q45・.cpg の名前の目視の便から)。

点検(食い違いは止まる): 鍵 (cpg_path, index) の重複 / 層が cs_v3 に在る / 一覧の `file`・`n_px` が在れば cs_v3 と同じ /
恒久除外の頁 0 / `kind` 列が在れば頁と層の行が対(q ごと)
印字(止まらない): 種別(ext)・a 札 v4・cra の読みの状態の数、a=1 の層の数(.cpg の発注は a 札を門にする —— 頼み手の意図を確かめる)

    ./venv/bin/python tools/census/cpg_order_check_20261212.py <一覧.csv>
"""
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
A4 = os.path.join(C, "cpg_a_verdict_v4_20261201.csv")


def main() -> int:
    p = sys.argv[1]
    print(f"[.cpg の層の発注の一覧の点検: {os.path.basename(p)}]  sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}")
    o = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    lay = [r for r in o if r.get("kind", "layer") == "layer"]
    need = {(r["cpg_path"], r["index"]) for r in lay}
    cs = {}
    for r in csv.DictReader(open(LAY, encoding="utf-8-sig")):
        k = (r["cpg_path"], r["index"])
        if k in need:
            cs[k] = r
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in csv.DictReader(open(A4, encoding="utf-8-sig")) if (r["cpg_path"], r["index"]) in need}
    excl = exclusions.load()
    bad = collections.Counter()
    if len(need) != len(lay):
        bad["鍵の重複"] += 1
    bad["cs_v3 に無い層"] += len(need - set(cs))
    if lay and "file" in lay[0]:
        bad["file が cs_v3 と違う"] += sum(r["file"] != cs[(r["cpg_path"], r["index"])]["file"] for r in lay if (r["cpg_path"], r["index"]) in cs)
    if lay and "n_px" in lay[0]:
        bad["n_px が cs_v3 と違う"] += sum(r["n_px"] != cs[(r["cpg_path"], r["index"])]["n_px"] for r in lay if (r["cpg_path"], r["index"]) in cs)
    bad["恒久除外の頁"] += sum(r["cpg_path"] in excl for r in o)
    if "kind" in o[0]:
        by = collections.defaultdict(list)
        for r in o:
            by[r["q"]].append(r)
        bad["頁と層の行が対にならない"] += sum(sorted(x["kind"] for x in v) != ["layer", "page"] or len({x["cpg_path"] for x in v}) != 1 for v in by.values())
    print(f"    層 {len(lay)} / 頁 {len({r['cpg_path'] for r in o})}")
    print("    種別 × a 札 v4 × 読み: " + " / ".join(f"{e} a={v} {s or '-'} {n}" for (e, v, s), n in sorted(collections.Counter(
        (cs[k]["ext"], a.get(k, "無し"), cs[k]["cra_status"]) for k in need if k in cs).items())))
    print(f"    a=1(決定論の除外)の層 {sum(a.get(k) == '1' for k in need)}(止めない。頼み手の意図を確かめる)")
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    print("    0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
