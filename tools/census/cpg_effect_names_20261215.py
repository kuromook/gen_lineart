#!/usr/bin/env python
"""**ComicStudio(.cpg)の層の名前に効果線らしい名前があるか**(Track Q の頼み `note_q_census_cpg_effect_layer_names_20261215.md`、
ユーザー 12-15 19:32 を Q が取り次いだ「census に問い合わせ、レイヤ名で効果線と見られるレイヤがあったかしらべてもらう
もしかしたら effect かもしれない」)。**集計で、札でも推測の列でもない。**

名前の正規化: NFKC(全角半角をそろえる)→ 前後の空白を削る → 小文字。部分一致は正規化した名前に語が含まれるか。
語の出所を3つに分けて印字する:
- Q: Q の頼みに在った語(effect・エフェクト・効果・集中・流線・スピード・speed・ウニ・フラッシュ・ベタフラ・カケアミ・動き・線)
  —— `線` は `線画` を含む名前を除く(頼みどおり。`キャラ線画` もこれで外れる)
- 表記ゆれ: census が足した Q の語の言い換え(かけあみ・かけ網・うに・ベタフラッシュ・集中線・流線・効果線・eff・fx)
- 目で拾った: census が .cpg の名前の上位 250(層の数の順、正規化の後)を目で見て拾った語(前面処理・スペルパワー・グラデ処理)。
  **効果線とは限らない**。拾い方はこの一行だけで、上位 250 の外は見ていない
表:
- .cpg: cs_v3 の層の表 v2(ComicStudio の表だけ)。中身あり = `.cra` で読めて `n_px_canvas` > 0。`.ctn`(トーン)・`.ctx`・`.clf` は画素の列が無いので「中身」を数えない
- .clip / .lip: 構造 DB の `layers`(フォルダーは `folder`)。比べるための数で、画素は見ない
出力(非公開): `data/census_full/cs_v3/cpg_effect_names_20261215.csv`(.cpg の名前 × 種類ごとの行)

    ./venv/bin/python tools/census/cpg_effect_names_20261215.py
"""
import collections
import csv
import os
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
COPIES = os.path.join(C, "cpg_page_file_copies_v1_20261213.csv")
OUT = os.path.join(C, "cpg_effect_names_20261215.csv")
TERMS = {
    "Q": ["effect", "エフェクト", "効果", "集中", "流線", "スピード", "speed", "ウニ", "フラッシュ", "ベタフラ", "カケアミ", "動き", "線"],
    "表記ゆれ": ["かけあみ", "かけ網", "うに", "ベタフラッシュ", "集中線", "効果線", "eff", "fx"],
    "目で拾った": ["前面処理", "スペルパワー", "グラデ処理"],
}


def norm(s):
    return unicodedata.normalize("NFKC", s or "").strip().lower()


def match(n, t):
    t = norm(t)
    if t == "線" and "線画" in n:
        return False
    return t in n


def main() -> int:
    print("[.cpg の層の名前に効果線らしい名前があるか(集計、札ではない)]")
    rows = list(csv.DictReader(open(LAY, encoding="utf-8-sig")))
    cp = {r["cpg_path"]: r for r in csv.DictReader(open(COPIES, encoding="utf-8-sig"))}
    byk = {(r["cpg_path"], r["index"]): r for r in rows}
    year = lambda p: cp.get(p, {}).get("year_label", "")
    work = lambda p: "\\".join(p.replace("/", "\\").split("\\")[:4])
    full = lambda r: r["ext"] == ".cra" and r["cra_status"] == "読めた" and int(r["n_px_canvas"] or 0) > 0
    print(f"    .cpg の層の表: 行 {len(rows):,}(頁 {len({r['cpg_path'] for r in rows}):,})")
    out = []
    for src, terms in TERMS.items():
        for t in terms:
            hit = [r for r in rows if match(norm(r["name"]), t)]
            exact = [r for r in hit if norm(r["name"]) == norm(t)]
            ext = collections.Counter(r["ext"] for r in hit)
            f = [r for r in hit if full(r)]
            par = collections.Counter(byk[(r["cpg_path"], r["parent_index"])]["name"] if r["parent_index"] else "(親なし)" for r in hit)
            print(f"    [{src}] {t}: 部分一致 {len(hit):,}(完全一致 {len(exact):,})/ 頁 {len({r['cpg_path'] for r in hit}):,} / 作品 {len({work(r['cpg_path']) for r in hit}):,} / "
                  + " ".join(f"{e} {n:,}" for e, n in ext.most_common()) + f" / 中身ありの .cra {len(f):,}(頁 {len({r['cpg_path'] for r in f}):,}・作品 {len({work(r['cpg_path']) for r in f}):,})")
            if hit:
                print(f"        年の札(層): " + " ".join(f"{y or '無'} {n:,}" for y, n in sorted(collections.Counter(year(r['cpg_path']) for r in hit).items())))
                print(f"        親の名前の上位: " + " / ".join(f"{a} {n:,}" for a, n in par.most_common(4)))
                print(f"        名前の種類 {len({norm(r['name']) for r in hit}):,}")
            for (nm, e), grp in collections.Counter((norm(r["name"]), r["ext"]) for r in hit).items():
                g = [r for r in hit if norm(r["name"]) == nm and r["ext"] == e]
                out.append(dict(source=src, term=t, name_norm=nm, exact=int(nm == norm(t)), ext=e, n_layers=len(g),
                                n_full=sum(full(r) for r in g), n_pages=len({r["cpg_path"] for r in g}),
                                n_works=len({work(r["cpg_path"]) for r in g}),
                                years=" ".join(f"{y}:{n}" for y, n in sorted(collections.Counter(year(r["cpg_path"]) for r in g).items())),
                                parents=" | ".join(f"{a}:{n}" for a, n in collections.Counter(
                                    byk[(r["cpg_path"], r["parent_index"])]["name"] if r["parent_index"] else "(親なし)" for r in g).most_common(3))))
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開)")

    print("[比べ: .clip / .lip(構造 DB の layers)]")
    con = db.connect()
    lay = con.execute("select l.name, l.folder, p.format from layers l join pages p using (page_path)").fetchall()
    for src, terms in TERMS.items():
        for t in terms:
            c = collections.Counter()
            for name, folder, fmt in lay:
                n = norm(name)
                if match(n, t):
                    c[(fmt, "フォルダー" if folder else "層", "完全" if n == norm(t) else "部分")] += 1
            print(f"    [{src}] {t}: " + (" / ".join(f"{f} {k} {m} {n:,}" for (f, k, m), n in sorted(c.items())) or "0"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
