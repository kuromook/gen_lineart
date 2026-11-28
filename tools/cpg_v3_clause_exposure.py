# -*- coding: utf-8 -*-
"""a の条項の脚(空 / 『資料』)が `.cpg` v3 にどれだけ当たるかを数える。**落とさない。a の数は動かさない。**

`.clip` での条項:
  - 空(定義C、作者 2026-11-11/13): 「画素が1つも無く、**自分のマスクも形を持たない**層」
  - 『資料』(v6〜v7): **`.clip`・非表示(層か祖先)・取り込み画像の層**で、名前か祖先が『資料』を含む層。
    作者のラベルで検定したのはこの母集団だけ(50層)。

`.cpg` v3 に在るもの / 無いもの:
  - 描いた画素の数(`.cra` の `n_px`、タイルの有無)は在る。**マスクの列は無い** → 定義C の後半を確かめられない
  - 取り込み画像の種別は無い(`.ctp`「下絵属性の画像」7層は抽出側の名付けで、取り込み画像かは未確認)
  → **どちらの条項もそのままは持っていけない**(規律13・9-5)。ここで数えるのは曝露の上界だけ。

名前は印字しない(数と拡張子だけ)。
"""
import collections
import csv
import io

LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"


def main():
    n_all = 0
    ext_all = collections.Counter()
    empty = collections.Counter()          # 理由 -> 層(.cra)
    empty_vis = collections.Counter()
    shiryou = collections.Counter()        # (ext, 名前か祖先, 表示) -> 層
    for r in csv.DictReader(io.open(LAYERS, encoding="utf-8", newline="")):
        n_all += 1
        e = r["ext"]
        ext_all[e] += 1
        if e == ".cra":
            if r["cra_status"] == "空(タイルが無い)":
                empty["タイルが無い"] += 1
                empty_vis[r["visible"]] += 1
            elif r["cra_status"] == "読めた" and r["n_px"] == "0":
                empty["読めたが描いた画素 0"] += 1
                empty_vis[r["visible"]] += 1
        if e == ".ctx":
            continue  # テキストの層は名前で何も決めない(条例9)
        in_name = "資料" in r["name"]
        in_anc = "資料" in (r["ancestors"] or "")
        if in_name or in_anc:
            where = "名前" if in_name and not in_anc else ("祖先" if in_anc and not in_name else "名前と祖先")
            shiryou[(e, where, "表示" if r["visible"] == "1" else ("非表示" if r["visible"] == "0" else "不明"))] += 1

    print(f"母集団: v3 の層 {n_all:,}(`.cra` {ext_all['.cra']:,})")
    print("\n== 空の候補(`.cra` だけ。マスクの列が無いので定義C の後半は確かめていない = 上界) ==")
    tot = sum(empty.values())
    for k, v in empty.items():
        print(f"  {k:<20}{v:>8,}")
    print(f"  計 {tot:,} / `.cra` {ext_all['.cra']:,} = {tot / ext_all['.cra']:.5f} / 全層 {n_all:,} = {tot / n_all:.5f}")
    print("  表示: " + " / ".join(f"{('表示' if k == '1' else '非表示' if k == '0' else '不明')} {v:,}" for k, v in sorted(empty_vis.items())))
    print("  注: 層の表示は自身の印だけ。祖先の非表示はここでは足していない")

    print("\n== 名前か祖先に『資料』(`.ctx` を除く。`.clip` の条項は取り込み画像・非表示の層に限っていた) ==")
    t2 = sum(shiryou.values())
    for k in sorted(shiryou, key=lambda k: -shiryou[k]):
        print(f"  {k[0]:<6}{k[1]:<8}{k[2]:<5}{shiryou[k]:>7,}")
    print(f"  計 {t2:,} / {n_all:,} = {t2 / n_all:.5f}")


if __name__ == "__main__":
    main()
