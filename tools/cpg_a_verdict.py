# -*- coding: utf-8 -*-
"""`.cpg`(ComicStudio v3)の a の判定。**`.clip`/`.lip` の a(v12)とは別の行。合算しない**(条例5・規律9-5)。

登録: `config/judge_anchor_registry.json` の `role_predictor/exclusion_axis/cpg_a_v1_empty_clause_20261129`
(ユーザーの決定 2026-11-29「案A」)。

脚(`.cpg` v1 では1本だけ):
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
OUT = "data/comicstudio/cpg_a_verdict_v1_20261129.csv"
CLIP_V12 = (219802, 437425)  # `.clip`/`.lip` の a v12(この器具では動かさない。並べて印字するだけ)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    print("層の表:", LAYERS, "sha256", sha(LAYERS)[:16])
    ver = {r["cpg_path"]: "v" + r["format_version"]
           for r in csv.DictReader(io.open(PAGES, encoding="utf-8", newline=""))}
    n = 0
    drop = collections.Counter()          # 理由 -> 層
    by_ver = collections.defaultdict(collections.Counter)
    n_ver = collections.Counter()
    not_judged = collections.Counter()    # 落とさなかった層を理由別に(規律9)
    with io.open(LAYERS, encoding="utf-8", newline="") as f, \
            io.open(OUT, "w", encoding="utf-8", newline="") as g:
        w = csv.writer(g)
        w.writerow(["cpg_path", "index", "ext", "a_cpg_v1", "reason"])
        for r in csv.DictReader(f):
            n += 1
            v = ver[r["cpg_path"]]
            n_ver[v] += 1
            reason = ""
            if r["ext"] == ".cra":
                if r["cra_status"] == "空(タイルが無い)":
                    reason = "空: タイルが無い"
                elif r["cra_status"] == "読めた" and r["n_px"] == "0":
                    reason = "空: 描いた画素0"
                elif r["cra_status"] == "読めた":
                    not_judged[".cra 描いた画素あり"] += 1
                else:
                    not_judged[".cra その他の状態"] += 1
            else:
                not_judged[f"{r['ext']}(脚が無い)"] += 1
            if reason:
                drop[reason] += 1
                by_ver[v][reason] += 1
            w.writerow([r["cpg_path"], r["index"], r["ext"], 1 if reason else 0, reason])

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
    print("\n== 前後(名前を付けて両方。規律10) ==")
    print(f"  `.cpg` の a  v0(脚なし)0 / {n:,} = 0.00000  →  **`.cpg` v1(空の条項){tot:,} / {n:,} = {tot / n:.5f}**")
    print(f"  `.clip`/`.lip` の a  v12 {CLIP_V12[0]:,} / {CLIP_V12[1]:,} = {CLIP_V12[0] / CLIP_V12[1]:.5f}(**動かない。合算しない**)")
    print(f"書いた: {OUT}")


if __name__ == "__main__":
    main()
