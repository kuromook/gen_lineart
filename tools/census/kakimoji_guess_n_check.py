#!/usr/bin/env python
"""**描き文字の推測の列の N の側の、作者の答えの上の的中と取りこぼし**(Track L の頼み
`note_l_census_kakimoji_guess_column_for_l_20261129.md`。規律13: L が列を使う前に)。
**新しい走行ではない** —— census が持つ作者の答えと、推測の列 `kakimoji_guess_20261125.csv` を突き合わせて数えるだけ。

- N = 推測の列の `rule` が N(名前に 描き文字・書き文字・かき文字、`下絵` で始まらない)の行。`kakimoji_guess` 1 = N が描き文字と推す /
  空 = N の規則に当たるが判じていない(訳は `status`)/ 列に N の行が無い = N の規則に当たらない
- 作者の答え(census が持つもの): 描き文字の42層(`kakimoji_author_answers_20261125.csv`。Q29 の一言を含む)/
  Q29 の20行(`answer_label`)/ Q31〜Q33 の札(`q_effect_author_labels_20261128.csv` の `label_source`=作者 の行だけ。
  写しから引いた15層は作者が見ていないので入れない)。同じ層は1つに畳む(畳んだ数を印字する)
- **Q30 の作者の20行**(`q30/q30_author_answers_20261125.csv`、11-29 に Q が写した、sha256 先頭 31a24f78e7984157)は `--with-q30` で足す
  (出力は `_v2`。前の出力は消さず、前後の数を両方印字する。規律10)。札の語 `描き文字` = 描き文字(併合の前の聞き取りで動きの線のボタンは無かった)
- 作者の側の読み: `描き文字と答えた`(42層)か `author_class_v2`=`描き文字・動きの線`(Q31〜Q33)= 描き文字。
  **Q31〜Q33 の札は動きの線を併せた分類**(ユーザー 11-28)。`フキダシか描き文字(1つのボタン)` = どちらか分からない(別に数える)。他 = 描き文字でない
- **答えの層は狙って引いた群**(名前 effect・描き文字に寄せた)。的中の率を母集団の率として引用しない

出力 `data/census_full/guess/kakimoji_guess_n_check_20261129.csv`(非公開。層の名前を含む)。
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = os.path.join(ROOT, "data", "census_full")
GUESS = os.path.join(F, "guess", "kakimoji_guess_20261125.csv")
OUT = os.path.join(F, "guess", "kakimoji_guess_n_check_20261129.csv")
OUT2 = os.path.join(F, "guess", "kakimoji_guess_n_check_v2_20261129.csv")
Q30 = "q30/q30_author_answers_20261125.csv"
Q30_SHA = "31a24f78e7984157"


def rd(p):
    return list(csv.DictReader(open(os.path.join(F, p), encoding="utf-8")))


def group(name):
    if "effect" in name.lower():
        return "名前に effect"
    if name.startswith("下絵"):
        return "下絵で始まる"
    if name == "線画":
        return "ちょうど 線画"
    return "その他の名前"


def main(with_q30: bool = False) -> int:
    out_path = OUT2 if with_q30 else OUT
    print("[描き文字の推測の列 N の側の的中と取りこぼし(Track L の頼み)]")
    c = db.connect()
    st = {(p, str(i)): (n or "", k) for p, i, n, k in c.execute(
        "select l.page_path, l.layer_id, l.name, k.v_layer_kind from layers l join v_layer_kind k using (page_path, layer_id)").fetchall()}
    g = {(r["page_path"], r["layer_id"]): r for r in csv.DictReader(open(GUESS, encoding="utf-8")) if r["rule"].startswith("N")}
    ans = collections.defaultdict(list)
    for r in rd("kakimoji_author_answers_20261125.csv"):
        ans[(r["page_path"], r["layer_id"])].append(("描き文字の42層", r["match"]))
    for r in rd("q29/q29_author_layer_answers_20261125.csv"):
        ans[(r["page_path"], r["layer_id"])].append(("Q29", r["answer_label"]))
    nq = collections.Counter()
    for r in rd("q31/q_effect_author_labels_20261128.csv"):
        nq[r["label_source"]] += 1
        if r["label_source"] == "作者":
            ans[(r["page_path"], r["layer_id"])].append(("Q31〜Q33", r["author_class_v2"]))
    if with_q30:
        import hashlib
        assert hashlib.sha256(open(os.path.join(F, Q30), "rb").read()).hexdigest().startswith(Q30_SHA), "Q30 の表の sha が違う"
        for r in rd(Q30):
            ans[(r["page_path"], r["layer_id"])].append(("Q30", "描き文字・動きの線" if r["author_label"] == "描き文字" else r["author_label"]))
        print("    Q30 の作者の20行を足す")
    print("    Q31〜Q33 の札: " + " / ".join(f"{a} {b}" for a, b in nq.items()) + "(作者の行だけ使う)")
    n_rows = sum(len(v) for v in ans.values())
    print(f"    在りかの行 {n_rows} → 層 {len(ans)}(畳んだ {n_rows - len(ans)})")

    out = []
    for k, s in ans.items():
        labs = {x[1] for x in s}
        y = ("描き文字" if labs & {"描き文字と答えた", "描き文字・動きの線"}
             else "分からない(フキダシか描き文字)" if "フキダシか描き文字(1つのボタン)" in labs else "描き文字でない")
        x = g.get(k)
        n = "1" if x and x["kakimoji_guess"] == "1" else ("空" if x else "規則に当たらない")
        name, kind = st.get(k, ("", "構造 DB に無い"))
        out.append(dict(page_path=k[0], layer_id=k[1], layer_name=name, v_layer_kind=kind, name_group=group(name),
                        author=y, n_guess=n, n_status=x["status"] if x else "",
                        sources=";".join(sorted({a for a, _ in s})), answers=";".join(sorted(labs))))
    t = collections.Counter((o["author"], o["n_guess"]) for o in out)
    print("\n    作者 × N(層):")
    for y in ("描き文字", "描き文字でない", "分からない(フキダシか描き文字)"):
        tot = sum(v for (a, _), v in t.items() if a == y)
        print(f"      {y:18s} {tot:4d}: N 1 {t[(y, '1')]:3d} / 空 {t[(y, '空')]:3d} / 規則に当たらない {t[(y, '規則に当たらない')]:3d}")
    n1 = [o for o in out if o["n_guess"] == "1"]
    hit = sum(o["author"] == "描き文字" for o in n1)
    print(f"\n    **N が 1 の層 {len(n1)} のうち作者が描き文字 {hit}**(外れ: "
          + ", ".join(f"{o['author']}・{o['name_group']}・{o['answers']}" for o in n1 if o["author"] != "描き文字") + ")")
    yes = [o for o in out if o["author"] == "描き文字"]
    miss = [o for o in yes if o["n_guess"] != "1"]
    print(f"    **作者が描き文字と答えた層 {len(yes)} のうち N が 1 {len(yes) - len(miss)} / 取りこぼし {len(miss)}**")
    print("    取りこぼしの名前の群 × 種別 × N:")
    for (a, b, cc), v in collections.Counter((o["name_group"], o["v_layer_kind"], o["n_guess"] + (":" + o["n_status"] if o["n_status"] else ""))
                                           for o in miss).most_common():
        print(f"      {v:3d}  {a} / {b} / N {cc}")
    print("    取りこぼしの在りか: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(o["sources"] for o in miss).most_common()))
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {out_path}({len(out)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main("--with-q30" in sys.argv))
