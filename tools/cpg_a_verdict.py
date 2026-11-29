# -*- coding: utf-8 -*-
"""`.cpg`(ComicStudio v3)の a の判定(v3 まで)。**`.clip`/`.lip` の a(v12)とは別の行。合算しない**(条例5・規律9-5)。

登録: `config/judge_anchor_registry.json` の `role_predictor/exclusion_axis/cpg_a_v1_empty_clause_20261129`
(ユーザーの決定 2026-11-29「案A」)。

v3 の脚(2026-11-29、ユーザー「入れて」。LS の問い「形の無いトーンの層を空の脚に入れて a v3 にするか」への答え):
  空(トーン)—— `.ctn` で形の表 `cs_ctn_shape_columns_PRIVATE_20261129.csv` の `ctn_status` が「タイルが無い」か
  「読めたが形の画素 `ctn_n_px` = 0」。根拠は `.clip` の定義C への作者の足し(11-11)「トーンを持ちつつ全体にマスク = 空」と、
  `.ctn` の形が CSP のマスクと HKR 954層で全部一致したこと(抽出の調べ)。`ctn_n_px_canvas` は使わない(置き方に依る)。
  **但し書き**: 脚を決める前に全体の数(空 66,800)を便の本文で見ていた / HKR は1作品・版5 / 版4 は縮小画の照合だけ。
  読めない 3層は札を付けず、理由別に数える。

v2 の脚(2026-11-29、ユーザー「つける　空やテンプレと同様に抽出時の除外対象」):
  型紙のしみ —— `.cra` で 名前 `グレーレイヤ`・8bit・`n_px`=4,723・タイル (512,512) の4つがそろう層。
  抽出の調べ(`note_census_cs_gray_layer_template_smudge_20261129.md`): 全部同じ薄いしみで、**ComicStudio 自身の縮小画にも
  出ない**(CS が表示・出力しない)。名前を外した署名でも同じ層だけに当たることを毎回印字する(規律13)。

v1 の脚:
  条項 空(定義C)—— `.cra` で「タイルが無い」か「読めたが描いた画素 `n_px` = 0」。
  定義C の後半(自分のマスクが形を持たない)は HKR2010ebook(1作品・版5)で、`.cra` のマスク 0 と答えが在る。
  **但し書き**: 1作品・版5だけ / CSP の変換が CS のマスクを落とした可能性は確かめられない / 版4 は答え合わせ無し。

使わないもの: `n_px_canvas`(置き方に依る。`n_px` は層の上の数で置き方に依らない)/ 名前(聞き取り保留)/ 拡張子だけの規則。
名前は印字しない。
"""
import collections
import csv
import hashlib
import io

LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"
PAGES = "data/comicstudio/comicstudio_v3_pages_20261128.csv"
CTN = "data/census/cs_ctn_shape_columns_20261129/cs_ctn_shape_columns_PRIVATE_20261129.csv"
OUT = "data/comicstudio/cpg_a_verdict_v3_20261129.csv"
SMUDGE = {"bits": "8", "n_px": "4723", "tile_x0": "512", "tile_y0": "512"}
CLIP_V12 = (219802, 437425)  # `.clip`/`.lip` の a v12(この器具では動かさない。並べて印字するだけ)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    print("層の表:", LAYERS, "sha256", sha(LAYERS)[:16])
    print("形の表:", CTN, "sha256", sha(CTN)[:16])
    ctn = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(io.open(CTN, encoding="utf-8", newline=""))}
    ctn_used = 0
    ver = {r["cpg_path"]: "v" + r["format_version"]
           for r in csv.DictReader(io.open(PAGES, encoding="utf-8", newline=""))}
    n = 0
    drop = collections.Counter()          # 理由 -> 層
    by_ver = collections.defaultdict(collections.Counter)
    n_ver = collections.Counter()
    not_judged = collections.Counter()    # 落とさなかった層を理由別に(規律9)
    smudge_noname = 0                     # 名前を外した署名で当たる層(規律13 の両面)
    with io.open(LAYERS, encoding="utf-8", newline="") as f, \
            io.open(OUT, "w", encoding="utf-8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["cpg_path", "index", "ext", "a_cpg_v1", "a_cpg_v2", "a_cpg_v3", "reason"])
        for r in csv.DictReader(f):
            n += 1
            v = ver[r["cpg_path"]]
            n_ver[v] += 1
            reason = ""
            sig = r["ext"] == ".cra" and all(r[k] == v for k, v in SMUDGE.items())
            smudge_noname += sig
            if sig and r["name"] == "グレーレイヤ":
                reason = "型紙のしみ"
            elif r["ext"] == ".cra":
                if r["cra_status"] == "空(タイルが無い)":
                    reason = "空: タイルが無い"
                elif r["cra_status"] == "読めた" and r["n_px"] == "0":
                    reason = "空: 描いた画素0"
                elif r["cra_status"] == "読めた":
                    not_judged[".cra 描いた画素あり"] += 1
                else:
                    not_judged[".cra その他の状態"] += 1
            elif r["ext"] == ".ctn":
                c = ctn[(r["cpg_path"], r["index"])]
                ctn_used += 1
                assert c["file"] == r["file"] and c["name"] == r["name"]
                if c["ctn_status"] == "空(タイルが無い)":
                    reason = "空(トーン): タイルが無い"
                elif c["ctn_status"] == "読めた" and c["ctn_n_px"] == "0":
                    reason = "空(トーン): 形の画素0"
                elif c["ctn_status"] == "読めた":
                    not_judged[".ctn 形あり"] += 1
                else:
                    not_judged[".ctn 読めない"] += 1
            else:
                not_judged[f"{r['ext']}(脚が無い)"] += 1
            if reason:
                drop[reason] += 1
                by_ver[v][reason] += 1
            v1 = 1 if reason.startswith("空:") else 0
            v2 = 1 if (v1 or reason == "型紙のしみ") else 0
            w.writerow([r["cpg_path"], r["index"], r["ext"], v1, v2, 1 if reason else 0, reason])

    tot = sum(drop.values())
    print(f"\n母集団: `.cpg` v3 の層 {n:,}(" + " / ".join(f"{v} {c:,}" for v, c in sorted(n_ver.items())) + ")")
    print("== 落とす(札を付ける)層。理由別 ==")
    for k, c in drop.items():
        print(f"  {k:<16}{c:>8,}")
    print("== 落とさない層。理由別(規律9) ==")
    for k, c in sorted(not_judged.items(), key=lambda x: -x[1]):
        print(f"  {k:<22}{c:>8,}")
    assert tot + sum(not_judged.values()) == n
    print("\n== 版ごと(1行にしない) ==")
    for v in sorted(n_ver):
        t = sum(by_ver[v].values())
        print(f"  {v}: {t:,} / {n_ver[v]:,} = {t / n_ver[v]:.5f}")
    assert ctn_used == len(ctn), (ctn_used, len(ctn))
    print(f"形の表の行 {len(ctn):,} = 結んだ `.ctn` 行 {ctn_used:,}")
    sm = drop["型紙のしみ"]
    tn = sum(c for k, c in drop.items() if k.startswith("空(トーン)"))
    v2 = tot - tn
    v1 = v2 - sm
    print(f"\n型紙のしみ: 名前つきの署名 {sm:,} / 名前を外した署名 {smudge_noname:,}" + ("(同じ)" if sm == smudge_noname else "  **食い違う**"))
    print("\n== 前後(名前を付けて両方。規律10) ==")
    print(f"  `.cpg` の a  v0(脚なし)0 / {n:,} = 0.00000")
    print(f"  `.cpg` の a  v1(空の条項){v1:,} / {n:,} = {v1 / n:.5f}")
    print(f"  `.cpg` の a  v2(空 + 型紙のしみ){v2:,} / {n:,} = {v2 / n:.5f}(純増 {sm:,})")
    print(f"  **`.cpg` の a  v3(v2 + 空(トーン)){tot:,} / {n:,} = {tot / n:.5f}**(純増 {tn:,})")
    print(f"  `.clip`/`.lip` の a  v12 {CLIP_V12[0]:,} / {CLIP_V12[1]:,} = {CLIP_V12[0] / CLIP_V12[1]:.5f}(**動かない。合算しない**)")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
