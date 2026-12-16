#!/usr/bin/env python
"""**ComicStudio(.cpg)の黒消しの札の表 v2**(v1 = `cpg_kuro_keshi_labels_20261213.py` に規則 3 を足した。
規則 1・2: Track Q の頼み `note_q_census_cpg_kuro_keshi_ruling_20261213.md`、ユーザーの裁定 12-13「確定してフローにする」。
規則 3: Track Q の頼み `note_q_census_q49_front_layer_kuro_keshi_ruling_20261216.md`、ユーザーの裁定 2026-12-16 20:40
「裁定にして札を頼む」(Q が取り次いだ)。v1 の表は消さない)。

.clip・.lip の黒消しの名前の裁定の表(12-09、`kk_labels_20261209.py`)と同じ形。.clip 系とは別の表(ユーザー 12-12)。
- 規則 1(フォルダー): 名前が `黒消し` に完全一致するフォルダー(`.clf`)の**直下**の層。層の名前は問わない。
  直下の子フォルダー(`.clf`)はフォルダーで層ではないので札を付けない(数は印字)
- 規則 2(名前): 名前が 12-08 の裁定の7つ(縦・横・横短・縦短・二本消し・三本消し・keshi)に**完全一致**する、フォルダーでない層
  (フォルダーの外も。前方一致は不可、空白も削らない)
- 規則 3(前面処理・名前): フォルダー `前面処理`(`.clf`)の**直下**で、名前が `レイヤー` に**完全一致**する、フォルダーでない層
  (前後の空白も含めて完全一致。`レイヤー 2` などは入らない)。作者の目視(Q47 18・Q49 30)は**表示の層だけ** ——
  非表示(自身か祖先)の層にも札を付け、`hidden_self_or_ancestor` = 1 で印(確かめていない)
- 印(落とさない): 空(`cra_status` が読めた でない、または画布の内の画素 `n_px_canvas` 0)/ 写しの組の遅い方の頁 /
  LS の a 札 v4 が 1 / 恒久除外の頁
- 既知セル(この器具が作っていない入力): Q45 の作者の札 27層(全部 黒消し)が札に在るか /
  規則 3: Q49 の作者の札 30層(全部 黒消し)と Q47 の作者の札の黒消しのうち名前が `レイヤー` の 18層が規則 3 に在るか /
  Q47 の `レイヤー 2` の2行(黒消しでない)が札に無いか
- 印字: 規則ごとの層・頁・作品(年の札の次のフォルダー)・年の札、種別、空、落としたもの(規律9)
- 確かめていない範囲(札に書かない): フォルダーの外の `レイヤー` などの黒消し / 1層に黒消しと他が混ざる層。
  作者の目視は 2011〜2015 の行だけ —— その外の年の層は札を付けて `in_hearing_years` = 0 で印
- 出力(非公開): `data/census_full/cs_v3/cpg_kuro_keshi_labels_v1_20261213.csv`

    ./venv/bin/python tools/census/cpg_kuro_keshi_labels_20261213.py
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
Q45 = os.path.join(C, "author_labels", "q45_cpg_author_labels_20261213.csv")
OUT = os.path.join(C, "cpg_kuro_keshi_labels_v2_20261216.csv")
Q47 = os.path.join(C, "author_labels", "q47_cpg_author_labels_20261215.csv")
Q49 = os.path.join(C, "author_labels", "q49_cpg_author_labels_20261216.csv")
FOLDER3, NAME3 = "前面処理", "レイヤー"
RULING3 = "ユーザー 2026-12-16 20:40「裁定にして札を頼む」(Q49 の結果、Track Q が取り次いだ)"
NAMES = {"縦", "横", "横短", "縦短", "二本消し", "三本消し", "keshi"}
FOLDER = "黒消し"
HEARING_YEARS = {"2011", "2012", "2013", "2014", "2015"}  # Q45 の作者の目視の行の年(Q の便)。外は札を付けるが印
RULING = "ユーザー 2026-12-13「確定してフローにする」(Q45 の結果への返事、Track Q が取り次いだ)。名前は 2026-12-08 の裁定(完全一致)"


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    print("[.cpg の黒消しの札 v2(規則 1・2 はユーザーの裁定 12-13、規則 3 は 12-16。Q が取り次いだ)]")
    rows = rd(LAY)
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(A4)}
    cp = {r["cpg_path"]: r for r in rd(COPIES)}
    excl = exclusions.load()
    folders = {(r["cpg_path"], r["index"]) for r in rows if r["name"] == FOLDER and r["ext"] == ".clf"}
    print(f"    フォルダー `{FOLDER}` {len(folders):,}(頁 {len({k[0] for k in folders}):,})")
    folders3 = {(r["cpg_path"], r["index"]) for r in rows if r["name"] == FOLDER3 and r["ext"] == ".clf"}
    print(f"    フォルダー `{FOLDER3}` {len(folders3):,}(頁 {len({k[0] for k in folders3}):,})")
    byk = {(r["cpg_path"], r["index"]): r for r in rows}

    def hidden(r):
        while True:
            if r["visible"] == "0":
                return True
            if not r["parent_index"]:
                return False
            r = byk[(r["cpg_path"], r["parent_index"])]
    hit, drop = {}, collections.Counter()
    for r in rows:
        k = (r["cpg_path"], r["index"])
        direct = bool(r["parent_index"]) and (r["cpg_path"], r["parent_index"]) in folders
        by_name = r["name"] in NAMES
        direct3 = bool(r["parent_index"]) and (r["cpg_path"], r["parent_index"]) in folders3
        if direct3 and r["ext"] != ".clf":
            if r["name"] == NAME3:
                assert not (direct or by_name)
                hit[k] = (r, "3")
                continue
            if r["name"].strip() == NAME3:
                drop["規則 3: 空白を削れば レイヤー になる層(当てない)"] += 1
            elif r["name"].startswith(NAME3):
                drop["規則 3: レイヤー で始まるが完全一致でない層(当てない)"] += 1
        if r["ext"] == ".clf":
            if direct3 and r["name"] == NAME3:
                drop["規則 3: 名前が レイヤー のフォルダー(層ではない)"] += 1
            if direct:
                drop["直下の子フォルダー(層ではない)"] += 1
            if by_name:
                drop["名前が完全一致のフォルダー"] += 1
            continue
        if not by_name and r["name"].strip() in NAMES:
            drop["空白を削れば一致する層(当てない)"] += 1
        if not by_name and not direct and any(r["name"].startswith(n) for n in NAMES if len(n) > 1):
            drop["前方一致だけの層(当てない)"] += 1
        if direct or by_name:
            hit[k] = (r, "1と2" if direct and by_name else ("1" if direct else "2"))
    print("    落とした/当てない: " + " / ".join(f"{x} {n:,}" for x, n in drop.most_common()))

    def empty(r):
        return not (r["cra_status"] == "読めた" and int(r["n_px_canvas"] or 0) > 0)

    def year(p):
        return cp.get(p, {}).get("year_label", "")

    def work(p):
        parts = p.replace("/", "\\").split("\\")
        return "\\".join(parts[:4])

    late = lambda p: bool(cp.get(p, {}).get("copy_group")) and cp[p]["earliest_in_group"] != "1"
    for rule in ("1", "2", "1と2", "3"):
        ks = [k for k, (_, ru) in hit.items() if ru == rule]
        if not ks:
            print(f"    規則 {rule}: 0")
            continue
        ps = {k[0] for k in ks}
        ext = collections.Counter(hit[k][0]["ext"] for k in ks)
        yrs = collections.Counter(year(k[0]) for k in ks)
        print(f"    規則 {rule}: 層 {len(ks):,} / 頁 {len(ps):,} / 作品 {len({work(p) for p in ps}):,} / 種別 "
              + " ".join(f"{e} {n:,}" for e, n in ext.most_common())
              + f" / 空 {sum(empty(hit[k][0]) for k in ks):,}(n_px > 0 だが画布の内 0: {sum(hit[k][0]['cra_status'] == '読めた' and int(hit[k][0]['n_px'] or 0) > 0 and int(hit[k][0]['n_px_canvas'] or 0) == 0 for k in ks):,})")
        print("        年の札(層): " + " ".join(f"{y or '無'} {n:,}" for y, n in sorted(yrs.items())))
        if rule == "3":
            print(f"        非表示(自身か祖先) {sum(hidden(hit[k][0]) for k in ks):,}(写しの組の遅い方の頁を除くと {sum(hidden(hit[k][0]) and not late(k[0]) for k in ks):,}。作者は見ていない)/ 写しの組の遅い方の頁の層 {sum(late(k[0]) for k in ks):,}"
                  f" / 中身あり {sum(not empty(hit[k][0]) for k in ks):,}")
        if rule not in ("1", "3"):
            print("        名前: " + " / ".join(f"{x} {n:,}" for x, n in collections.Counter(hit[k][0]["name"] for k in ks).most_common()))
        else:
            print(f"        名前の種類 {len({hit[k][0]['name'] for k in ks}):,}(上位3の層数: "
                  + " / ".join(str(n) for _, n in collections.Counter(hit[k][0]["name"] for k in ks).most_common(3)) + ")")
    allk = list(hit)
    ps = {k[0] for k in allk}
    print(f"    計: 層 {len(allk):,} / 頁 {len(ps):,} / 作品 {len({work(p) for p in ps}):,} / 年の札 {len({year(p) for p in ps}):,}")
    print(f"    印(落とさない): 空 {sum(empty(hit[k][0]) for k in allk):,} / 写しの組の遅い方の頁の層 {sum(late(k[0]) for k in allk):,} / "
          f"a 札 v4 が 1 {sum(a.get(k) == '1' for k in allk):,} / a 札に無い {sum(k not in a for k in allk):,} / 恒久除外の頁の層 {sum(k[0] in excl for k in allk):,}")
    has_child = {(r["cpg_path"], r["parent_index"]) for r in rows if r["parent_index"]}
    print(f"    フォルダー `{FOLDER}` のうち子を持たない {len(folders - has_child):,}")
    out_y = [k for k in allk if hit[k][1] != "3" and year(k[0]) not in HEARING_YEARS]
    print(f"    規則 1・2 で作者の目視の年(2011〜2015)の外の層 {len(out_y):,}(頁 {len({k[0] for k in out_y}):,}、年 "
          + " ".join(f"{y} {n}" for y, n in sorted(collections.Counter(year(k[0]) for k in out_y).items())) + ")。札は付けて印")
    q = {(r["cpg_path"], r["index"]): r["author_label"] for r in rd(Q45)}
    inq = [k for k in q if k in hit]
    print(f"    既知セル: Q45 の作者の札 {len(q)}(黒消し {sum(v == '黒消し' for v in q.values())})のうち札に在る {len(inq)} "
          f"(規則 " + " ".join(f"{ru} {n}" for ru, n in collections.Counter(hit[k][1] for k in inq).items()) + ")")
    bad = len(inq) != len(q)
    q49 = {(r["cpg_path"], r["index"]): r["author_label"] for r in rd(Q49)}
    q47 = {(r["cpg_path"], r["index"]): r["author_label"] for r in rd(Q47)}
    q47n = {k: (v, byk[k]["name"]) for k, v in q47.items()}
    in49 = collections.Counter((q49[k], hit[k][1] if k in hit else "札に無い") for k in q49)
    in47 = collections.Counter((v, n if n.startswith(NAME3) else "他の名前", hit[k][1] if k in hit else "札に無い") for k, (v, n) in q47n.items())
    print("    既知セル(規則 3): Q49 の作者の札 " + " / ".join(f"{a} × 規則 {b} {n}" for (a, b), n in sorted(in49.items())))
    print("    既知セル(規則 3): Q47 の作者の札 " + " / ".join(f"{a} × {nm} × 規則 {b} {n}" for (a, nm, b), n in sorted(in47.items())))
    bad |= any(b != "3" for (a, b) in in49) or any(a != "黒消し" for (a, b) in in49)
    bad |= any(b != "札に無い" and a != "黒消し" for (a, nm, b) in in47)
    bad |= sum(n for (a, nm, b), n in in47.items() if a == "黒消し" and nm == NAME3 and b == "3") != 18
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cpg_path", "index", "ext", "name", "rule", "year_label", "empty", "copy_late_page",
                                           "in_hearing_years", "hidden_self_or_ancestor", "a_cpg_v4", "excluded_page", "label", "label_source", "ruling"])
        w.writeheader()
        for k, (r, rule) in sorted(hit.items(), key=lambda x: (x[0][0], int(x[0][1]))):
            w.writerow(dict(cpg_path=k[0], index=k[1], ext=r["ext"], name=r["name"], rule=rule, year_label=year(k[0]),
                            empty=int(empty(r)), copy_late_page=int(late(k[0])),
                            in_hearing_years=int(year(k[0]) in HEARING_YEARS) if rule != "3" else "",
                            hidden_self_or_ancestor=int(hidden(r)), a_cpg_v4=a.get(k, ""),
                            excluded_page=int(k[0] in excl), label="黒消し",
                            label_source={"1": "ユーザーの裁定(フォルダーの直下)", "2": "ユーザーの裁定(名前)",
                                          "1と2": "ユーザーの裁定(フォルダーの直下と名前)", "3": "ユーザーの裁定(前面処理・名前)"}[rule],
                            ruling=RULING3 if rule == "3" else RULING))
    print(f"    → {OUT}({len(hit):,} 行、非公開)")
    if bad:
        print("    **食い違い**: 作者の札(Q45・Q47・Q49)と規則が合わない")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
