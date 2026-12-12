#!/usr/bin/env python
"""**ComicStudio(.cpg)の背面処理のトーンの札の表 v1**(Track Q の頼み `note_q_census_cpg_back_tone_labels_and_namecheck12_20261212.md` の 1、
ユーザー 12-12: .lip の `背面処理` フォルダーの裁定を .cpg のフォルダーに「当てる・テキストと子フォルダーは除く」)。

.clip・.lip の裁定(12-09)と同じ形。.clip の背面処理の札の表とは別の表(.clip 系と ComicStudio 系は表を分ける、ユーザー 12-12)。
- 規則 1(名前): 名前が おどろ1114・おどろ1136・おどろ1135・おどろ515・おどろ513・マーブル DE361・トローン1024 に**完全一致**
- 規則 2(フォルダー): 名前が `背面処理` に完全一致するフォルダー(cs_v3 で `.clf`、子を持つ)の**直下**の層。
  除く: 名前 `乳首グラデ`・`キャラ線画`(裁定の除外)、テキストの層 `.ctx`、子フォルダー(`.clf`)とその中身(直下でないので入らない)
- 印字: 規則ごとの層の数と種別、除いたものを理由別に(規律9)、両方に当たる層、LS の a 札 v4 が 1 の層(落とさず印)、恒久除外の頁
- 名前の数は曝露で、的中ではない(規律13)。作者の目視は Q の便(.cpg の12層)
- 出力(非公開): `data/census_full/cs_v3/cpg_back_tone_labels_v1_20261212.csv`(1行1層: cpg_path・index・ext・name・rule・a_cpg_v4)

    ./venv/bin/python tools/census/cpg_back_tone_labels_20261212.py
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
OUT = os.path.join(C, "cpg_back_tone_labels_v1_20261212.csv")
NAMES = {"おどろ1114", "おどろ1136", "おどろ1135", "おどろ515", "おどろ513", "マーブル DE361", "トローン1024"}
FOLDER = "背面処理"
EXCL_NAMES = {"乳首グラデ", "キャラ線画"}


def main() -> int:
    print("[.cpg の背面処理のトーンの札 v1(ユーザー 12-12)]")
    rows = list(csv.DictReader(open(LAY, encoding="utf-8-sig")))
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in csv.DictReader(open(A4, encoding="utf-8-sig"))}
    excl = exclusions.load()
    folders = {(r["cpg_path"], r["index"]) for r in rows if r["name"] == FOLDER and r["ext"] == ".clf"}
    has_child = {(r["cpg_path"], r["parent_index"]) for r in rows if r["parent_index"]}
    print(f"    フォルダー `{FOLDER}` {len(folders):,}(子を持つ {len(folders & has_child):,})")
    hit, drop = {}, collections.Counter()
    for r in rows:
        k = (r["cpg_path"], r["index"])
        by_name = r["name"] in NAMES
        direct = (r["cpg_path"], r["parent_index"]) in folders if r["parent_index"] else False
        if direct:
            if r["name"] in EXCL_NAMES:
                drop[f"直下で裁定の除外の名前 {r['name']}"] += 1; direct = False
            elif r["ext"] == ".ctx":
                drop["直下のテキストの層"] += 1; direct = False
            elif r["ext"] == ".clf":
                drop["直下の子フォルダー"] += 1; direct = False
        if by_name or direct:
            hit[k] = (r, "名前と直下" if by_name and direct else ("名前" if by_name else "直下"))
    print(f"    除いた: " + " / ".join(f"{a_} {b:,}" for a_, b in drop.most_common()))
    t = collections.Counter((rule, r["ext"]) for r, rule in hit.values())
    print(f"    札 {len(hit):,} 層 / 頁 {len({k[0] for k in hit}):,}: " + " / ".join(f"{rule} {e} {n:,}" for (rule, e), n in sorted(t.items())))
    print(f"    a 札 v4 が 1 の層 {sum(a.get(k) == '1' for k in hit):,}(落とさず印)/ a 札に無い層 {sum(k not in a for k in hit):,} / 恒久除外の頁の層 {sum(k[0] in excl for k in hit):,}")
    nm = collections.Counter(r["name"] for r, rule in hit.values() if rule != "名前")
    print("    直下の層の名前の上位: " + " / ".join(f"{a_} {b:,}" for a_, b in nm.most_common(8)))
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cpg_path", "index", "ext", "name", "rule", "label", "a_cpg_v4", "excluded_page"])
        w.writeheader()
        for k, (r, rule) in sorted(hit.items(), key=lambda x: (x[0][0], int(x[0][1]))):
            w.writerow(dict(cpg_path=k[0], index=k[1], ext=r["ext"], name=r["name"], rule=rule, label="背面処理のトーン",
                            a_cpg_v4=a.get(k, ""), excluded_page=int(k[0] in excl)))
    print(f"    → {OUT}({len(hit):,} 行、非公開)。名前の数は曝露で的中ではない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
