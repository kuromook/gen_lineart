#!/usr/bin/env python
"""**ComicStudio(.cpg)の描き文字の推測の列 v1**(Track Q の頼み `note_q_census_cpg_kakimoji_kuro_shiro_moji_guess_column_20261212.md`、
ユーザー 12-12「推測の列として上げる」。**裁定ではない**)。

根拠: .cpg の12層の目視で、この群の 4/4 を作者が「描き文字・動きの線」(4層の目視で、的中率ではない。規律13)。
規則: 名前が `黒文字` または `白文字` に**完全一致**、種別 `.cra`、親(`parent_index`)が名前 `描き文字` の `.clf` → 描き文字(推測)
- フォルダーの外の同じ名前の層は当てない(数だけ印字)
- 印(落とさない): 空(cra_status が読めていない・画素 0)、LS の a 札 v4 が 1、恒久除外の頁
- 印字: 名前 × 直下/外 × 描いた/空、印ごとの数(規律9)
- 出力(非公開): `data/census_full/cs_v3/cpg_kakimoji_guess_v1_20261212.csv`(1行1層: cpg_path・index・name・kakimoji_guess_cpg_folder_moji・
  drawn・a_cpg_v4・excluded_page・basis)

    ./venv/bin/python tools/census/cpg_kakimoji_guess_20261212.py
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
A4 = os.path.join(C, "cpg_a_verdict_v4_20261201.csv")
OUT = os.path.join(C, "cpg_kakimoji_guess_v1_20261212.csv")
NAMES = {"黒文字", "白文字"}
FOLDER = "描き文字"
BASIS = "目視 4/4(12-12、.cpg の12層の便)。推測で裁定ではない"


def main() -> int:
    print("[.cpg の描き文字の推測の列 v1(ユーザー 12-12「推測の列として上げる」)]")
    rows = list(csv.DictReader(open(LAY, encoding="utf-8-sig")))
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in csv.DictReader(open(A4, encoding="utf-8-sig"))}
    excl = exclusions.load()
    folders = {(r["cpg_path"], r["index"]) for r in rows if r["name"] == FOLDER and r["ext"] == ".clf"}
    print(f"    フォルダー `{FOLDER}` {len(folders):,}")
    tab, out = collections.Counter(), []
    for r in rows:
        if r["name"] not in NAMES:
            continue
        k = (r["cpg_path"], r["index"])
        direct = bool(r["parent_index"]) and (r["cpg_path"], r["parent_index"]) in folders
        drawn = r["cra_status"] == "読めた" and int(r["n_px"] or 0) > 0
        tab[(r["name"], r["ext"], "直下" if direct else "外", "描いた" if drawn else "空")] += 1
        if not direct or r["ext"] != ".cra":
            continue
        out.append(dict(cpg_path=k[0], index=k[1], name=r["name"], kakimoji_guess_cpg_folder_moji=1, drawn=int(drawn),
                        a_cpg_v4=a.get(k, ""), excluded_page=int(k[0] in excl), basis=BASIS))
    for key, n in sorted(tab.items()):
        print(f"    {' '.join(key)} {n:,}")
    print(f"    推測の列 {len(out):,} 層 / 頁 {len({o['cpg_path'] for o in out}):,}: 描いた {sum(o['drawn'] for o in out):,} / 空 {sum(1 - o['drawn'] for o in out):,}")
    print(f"    印(落とさない): a 札 v4 が 1 {sum(o['a_cpg_v4'] == '1' for o in out):,} / a 札に無い {sum(o['a_cpg_v4'] == '' for o in out):,} / 恒久除外の頁 {sum(o['excluded_page'] for o in out):,}")
    print(f"    描いた層で a=1: {sum(o['a_cpg_v4'] == '1' and o['drawn'] for o in out):,} / 空で a=0: {sum(o['a_cpg_v4'] == '0' and not o['drawn'] for o in out):,}")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開)。名前とフォルダーで引いた推測で、数は曝露であって的中ではない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
