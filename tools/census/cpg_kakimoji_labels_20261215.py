#!/usr/bin/env python
"""**ComicStudio(.cpg)の描き文字の札の表 v1**(Track Q の頼み `note_q_census_cpg_kakimoji_ruling_20261215.md`、
ユーザーの裁定 12-15 19:30 を Q が取り次いだ: 逐語「A と B を裁定にする」(Q46 の結果への答え))。

.cpg の黒消しの札 v1(`cpg_kuro_keshi_labels_20261213.py`)と同じ形。札は「描き文字・動きの線」(ユーザー 11-28 の1分類)。
- 規則 A: 名前が `描き文字` に**完全一致**する、フォルダー(`.clf`)でない層
- 規則 B: フォルダー `描き文字`(`.clf`)の**直下**で、名前が `黒文字`・`白文字` に**完全一致**する層
- **C(直下のその他の名前)は札にしない**(裁定)。数だけ印字
- 印(落とさない): 空(`cra_status` が読めた でない、または画布の内の画素 `n_px_canvas` 0)/ 写しの組の遅い方の頁 /
  作者の目視の年の外(A 2008〜2013、B 2012〜2015。Q の便)/ LS の a 札 v4 が 1 / 恒久除外の頁
  —— ユーザー 12-13 の黒消しと同じ扱い(目視の年の外も札を付けたまま印)
- 既知セル(この器具が作っていない入力): Q46 の作者の札 30層。A・B の行は札に在り、C の行は札に無いはず
- 推測の列 `cpg_kakimoji_guess_v1` との差を印字(B と同じ範囲のはず)
- 出力(非公開): `data/census_full/cs_v3/cpg_kakimoji_labels_v1_20261215.csv`

    ./venv/bin/python tools/census/cpg_kakimoji_labels_20261215.py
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
COPIES = os.path.join(C, "cpg_page_file_copies_v1_20261213.csv")
Q46 = os.path.join(C, "author_labels", "q46_cpg_author_labels_20261215.csv")
GUESS = os.path.join(C, "cpg_kakimoji_guess_v1_20261212.csv")
OUT = os.path.join(C, "cpg_kakimoji_labels_v1_20261215.csv")
NAME_A = "描き文字"
FOLDER = "描き文字"
NAMES_B = {"黒文字", "白文字"}
HEARING = {"A": {str(y) for y in range(2008, 2014)}, "B": {str(y) for y in range(2012, 2016)}}
LABEL = "描き文字・動きの線"
RULING = "ユーザー 2026-12-15 19:30「A と B を裁定にする」(Q46 の結果への答え、Track Q が取り次いだ)"


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    print("[.cpg の描き文字の札 v1(ユーザーの裁定 12-15、Q が取り次いだ)]")
    rows = rd(LAY)
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(A4)}
    cp = {r["cpg_path"]: r for r in rd(COPIES)}
    excl = exclusions.load()
    folders = {(r["cpg_path"], r["index"]) for r in rows if r["name"] == FOLDER and r["ext"] == ".clf"}
    print(f"    フォルダー `{FOLDER}` {len(folders):,}(頁 {len({k[0] for k in folders}):,})")
    hit, drop = {}, collections.Counter()
    for r in rows:
        k = (r["cpg_path"], r["index"])
        direct = bool(r["parent_index"]) and (r["cpg_path"], r["parent_index"]) in folders
        if r["ext"] == ".clf":
            if r["name"] == NAME_A:
                drop["名前が描き文字のフォルダー(層ではない)"] += 1
            continue
        if r["name"] == NAME_A:
            hit[k] = (r, "A")
        elif direct and r["name"] in NAMES_B:
            hit[k] = (r, "B")
        elif direct:
            drop["C: 直下のその他の名前(札にしない)"] += 1
        elif r["name"] in NAMES_B:
            drop["直下でない 黒文字・白文字(当てない)"] += 1
        elif r["name"].strip() == NAME_A:
            drop["空白を削れば描き文字になる層(当てない)"] += 1
    print("    札にしない/当てない: " + " / ".join(f"{x} {n:,}" for x, n in drop.most_common()))

    def empty(r):
        return not (r["cra_status"] == "読めた" and int(r["n_px_canvas"] or 0) > 0)

    def empty_npx(r):  # 推測の列 v1 の定義(画布の外も数える n_px)
        return not (r["cra_status"] == "読めた" and int(r["n_px"] or 0) > 0)

    year = lambda p: cp.get(p, {}).get("year_label", "")
    work = lambda p: "\\".join(p.replace("/", "\\").split("\\")[:4])
    late = lambda p: bool(cp.get(p, {}).get("copy_group")) and cp[p]["earliest_in_group"] != "1"
    for rule in ("A", "B"):
        ks = [k for k, (_, ru) in hit.items() if ru == rule]
        ps = {k[0] for k in ks}
        full = [k for k in ks if not empty(hit[k][0])]
        print(f"    規則 {rule}: 層 {len(ks):,} / 頁 {len(ps):,} / 作品 {len({work(p) for p in ps}):,} / 種別 "
              + " ".join(f"{e} {n:,}" for e, n in collections.Counter(hit[k][0]['ext'] for k in ks).most_common()))
        print(f"        中身あり(n_px_canvas > 0) {len(full):,}(うち写しの遅い方 {sum(late(k[0]) for k in full):,})/ 空 {len(ks) - len(full):,}"
              f" / n_px で数えると中身あり {sum(not empty_npx(hit[k][0]) for k in ks):,}")
        print(f"        中身あり: 頁 {len({k[0] for k in full}):,} / 作品 {len({work(k[0]) for k in full}):,}")
        print("        年の札(層): " + " ".join(f"{y or '無'} {n:,}" for y, n in sorted(collections.Counter(year(k[0]) for k in ks).items())))
        print("        年の札(中身あり): " + " ".join(f"{y or '無'} {n:,}" for y, n in sorted(collections.Counter(year(k[0]) for k in full).items())))
        out_y = [k for k in ks if year(k[0]) not in HEARING[rule]]
        print(f"        作者の目視の年の外 {len(out_y):,}(中身あり {sum(not empty(hit[k][0]) for k in out_y):,})")
        if rule == "B":
            print("        名前: " + " / ".join(f"{x} {n:,}" for x, n in collections.Counter(hit[k][0]['name'] for k in ks).most_common()))
    allk = list(hit)
    ps = {k[0] for k in allk}
    print(f"    計: 層 {len(allk):,} / 頁 {len(ps):,} / 作品 {len({work(p) for p in ps}):,}")
    print(f"    印(落とさない): 空 {sum(empty(hit[k][0]) for k in allk):,} / 写しの組の遅い方の頁の層 {sum(late(k[0]) for k in allk):,} / "
          f"a 札 v4 が 1 {sum(a.get(k) == '1' for k in allk):,} / a 札に無い {sum(k not in a for k in allk):,} / 恒久除外の頁の層 {sum(k[0] in excl for k in allk):,}")
    print(f"    空と a 札 v4: 空で a=1 {sum(empty(hit[k][0]) and a.get(k) == '1' for k in allk):,} / 中身ありで a=1 {sum(not empty(hit[k][0]) and a.get(k) == '1' for k in allk):,}")
    g = {(r["cpg_path"], r["index"]) for r in rd(GUESS) if r["kakimoji_guess_cpg_folder_moji"] == "1"}
    b = {k for k, (_, ru) in hit.items() if ru == "B"}
    print(f"    推測の列 v1 との差: 推測 {len(g):,} / 規則 B {len(b):,} / 推測だけ {len(g - b):,} / B だけ {len(b - g):,}")
    bad = bool(g ^ b)
    q = {(r["cpg_path"], r["index"]): r["author_label"] for r in rd(Q46)}
    qa = collections.Counter((hit[k][1] if k in hit else "札に無い", v) for k, v in q.items())
    print("    既知セル(Q46 の作者の札 30): " + " / ".join(f"{ru} × {v} {n}" for (ru, v), n in sorted(qa.items())))
    bad |= any(ru != "札に無い" and v != LABEL for (ru, v) in qa)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cpg_path", "index", "ext", "name", "rule", "year_label", "empty", "copy_late_page",
                                           "in_hearing_years", "a_cpg_v4", "excluded_page", "label", "label_source", "ruling"])
        w.writeheader()
        for k, (r, rule) in sorted(hit.items(), key=lambda x: (x[0][0], int(x[0][1]))):
            w.writerow(dict(cpg_path=k[0], index=k[1], ext=r["ext"], name=r["name"], rule=rule, year_label=year(k[0]),
                            empty=int(empty(r)), copy_late_page=int(late(k[0])),
                            in_hearing_years=int(year(k[0]) in HEARING[rule]), a_cpg_v4=a.get(k, ""),
                            excluded_page=int(k[0] in excl), label=LABEL,
                            label_source="ユーザーの裁定(名前)" if rule == "A" else "ユーザーの裁定(フォルダーの直下と名前)",
                            ruling=RULING))
    print(f"    → {OUT}({len(hit):,} 行、非公開)")
    if bad:
        print("    **食い違い**: 推測の列 v1 と規則 B の集合が違う、または作者の札が描き文字でない層が札に在る")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
