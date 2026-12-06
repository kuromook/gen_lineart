#!/usr/bin/env python
"""**名前の外の層の作者の札の列(Q35)**—— Track Q の頼み `note_q_census_q35_author_answers_20261207.md`。
ユーザー 12-07: Q の案「作者の答え 19行を census に渡す」に「2をやって1」。

**作者の答えで、推測の列ではない。** 新しい走行はしない。札の語は聞き取りのボタンのまま、一言は逐語(規律6)。

- 作者の答え 19行: Q の表 `q35_author_answers_20261207.csv`(sha256 先頭 61086ab03b7d8f16)。`label_source` = `作者`
- **名前 effect の層の札の表(`q_effect_author_labels_20261128.csv`、Q31〜Q33)とは別の表にする**(census の判断 12-07):
  母集団が違う(名前・祖先に effect・成人修正・モザイクが**無い**層)。1つの表にすると、2つの群を足した数が出回る
- 点検: 鍵の重複 / Q35 の一覧に在る / Q35 の作者の20行の画の一覧に在る / 名前 effect の札の表と重ならない / 描かなかった層(白一色の q35_10)が無い
- 写しの組(`page_file_copies_20261123.csv`)の遅い方への写しは**しない**(頼まれていない)。組に入る頁の数だけ印字する
- **但し書き(列の説明)**: 群に寄せて引いた行(長方形の和の割合 ≥ .8 から 13・名前が線画の層から 3・取りこぼしの覗き 3)。
  **黒消しの数を名前の外の黒消しの割合として引用しない**

出力 `data/census_full/q35/q35_author_labels_20261207.csv`(非公開)。
"""
import collections
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "q35")
ANS = os.path.join(D, "q35_author_answers_20261207.csv")
SHA = "61086ab03b7d8f16"
ORDER = os.path.join(ROOT, "outbox", "q35_kuro_keshi_outside_names_order_20261129.csv")
DRAW = os.path.join(ROOT, "outbox", "q35_draw20_images_order_20261206.csv")
EFFECT = os.path.join(ROOT, "data", "census_full", "q31", "q_effect_author_labels_20261128.csv")
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")
OUT = os.path.join(D, "q35_author_labels_20261207.csv")
MERGE = {"描き文字": "描き文字・動きの線", "動きの線": "描き文字・動きの線"}


def main() -> int:
    print("[名前の外の層の作者の札の列(Q35、Track Q の頼み)]")
    s = hashlib.sha256(open(ANS, "rb").read()).hexdigest()
    print(f"    {os.path.basename(ANS)} sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    ans = list(csv.DictReader(open(ANS, encoding="utf-8")))
    key = lambda r: (r["page_path"], int(r["layer_id"]))
    bad = collections.Counter()
    if len({key(r) for r in ans}) != len(ans):
        bad["鍵の重複"] += 1
    order = {key(r) for r in csv.DictReader(open(ORDER, encoding="utf-8"))}
    draw = [r for r in csv.DictReader(open(DRAW, encoding="utf-8")) if r["kind"] == "layer"]
    drawk = {key(r): r["q"] for r in draw}
    eff = {key(r) for r in csv.DictReader(open(EFFECT, encoding="utf-8"))}
    for r in ans:
        k = key(r)
        if k not in order: bad["Q35 の一覧に無い"] += 1
        if k not in drawk: bad["作者の20行の画の一覧に無い"] += 1
        if k in eff: bad["名前 effect の札の表と重なる"] += 1
    same = sum(drawk.get(key(r)) == r["item_id"].replace("_r", "_") for r in ans)
    print(f"    聞き取りの item_id の番号と画の q 番号が同じ行 {same}(聞き取りは別の順に並べ直した。鍵 page_path・layer_id で引く)")
    unasked = sorted(q for k, q in drawk.items() if k not in {key(r) for r in ans})
    print(f"    作者の答え {len(ans)} 行 / 画の層 {len(draw)}(問わなかった層: {', '.join(unasked)})")
    print("    札: " + " / ".join(f"{k} {v}" for k, v in collections.Counter(r["author_label"] for r in ans).most_common()))
    grp = {r["page_path"] for r in csv.DictReader(open(COPIES, encoding="utf-8")) if r["copy_group"]}
    print(f"    写しの組に入る頁 {sum(r['page_path'] in grp for r in ans)} / {len(ans)}(遅い方への写しはしていない)")
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    out = [dict(page_path=r["page_path"], layer_id=int(r["layer_id"]), author_label=r["author_label"], comment=r["comment"],
                label_source="作者", registration=r["registration"], item_id=r["item_id"], copied_from_page="",
                author_class_v2=MERGE.get(r["author_label"], r["author_label"]), name_population="名前の外")
           for r in ans]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)。0 違い")
    print("    但し書き: 群に寄せて引いた札。黒消しの数を名前の外の割合として引用しない。名前 effect の札の表とは足さない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
