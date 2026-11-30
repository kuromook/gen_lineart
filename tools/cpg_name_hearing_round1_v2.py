# -*- coding: utf-8 -*-
"""`.cpg` の名前の聞き取り 第1回を、絵つきで出し直す(ユーザー 2026-11-30「１」= LS の案「20行に見本の層の絵を添える」)。

前の版(`cpg_name_hearing_round1_rows.py`、11-28)から変えたこと(数を見る前に書く。規律9):
  - **並べ替えを「札の付いていない層」の数に**: a v3(11-29)で既に札の付いた層は名前の規則で動かないので、
    問う値打ちは札なしの層の数で決まる。札なしが 0 の行は入れない
  - 落とすもの・初期値の決め方は前の版と同じ: 行0 トーン(`.ctn` 全部)/ 行1 テキスト(`.ctx` 全部、名前は出さない)/
    名前に `描き文字` を含む行は出さない(Track Q)/ `.clip` で確定の名前で種別が対応する行(raster↔`.cra`・folder↔`.clf`)は
    作者の前の答えを初期値に
  - 20行(作者の聞き取りの上限。1回 30問以下にも収まる)
  - **見本の層**: 行ごとに札なしの層から 2つ。別の作品から、版4・版5 が両方在れば1つずつ。seed 固定
    テキストの行は絵を描けない(抽出側は `.ctx` を描かない)ので見本を取らない
  - **フォルダーの行は入れない**(ユーザー 2026-11-30「１」)。`.clip` と同じくフォルダーの規則はフォルダー自身だけに効き、
    フォルダーは画素を持たないので、答えがどうでも絵の画素は動かない。空いた行はラスターなどの行で埋める
名前は印字しない(`.ctx`)。原稿の路は data/ の表にだけ書く。
"""
import collections
import csv
import io
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from picture_exclusion_filter import load_rules  # noqa: E402

TABLE = "config/picture_exclusion_draft_20261111.tsv"
LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"
PAGES = "data/comicstudio/comicstudio_v3_pages_20261128.csv"
VERDICT = "data/comicstudio/cpg_a_verdict_v3_20261129.csv"
CTN = "data/census/cs_ctn_shape_columns_20261129/cs_ctn_shape_columns_PRIVATE_20261129.csv"
OUT_ROWS = "data/comicstudio/cpg_name_hearing_round1_v2_rows_20261130.csv"
OUT_SAMPLES = "data/comicstudio/cpg_name_hearing_round1_v2_samples_PRIVATE_20261130.csv"
N_ROWS = 20
N_SAMPLES = 2
SEED = 20261130
KIND_LABEL = {".ctn": "トーン", ".ctx": "テキスト", ".cra": "ラスター", ".clf": "フォルダー",
              ".cgu": "圧縮", ".cbt": "cbt", ".ctp": "下絵属性の画像", ".csa": "クイックマスク"}


def work_of(p):
    return "\\".join(p.replace("/", "\\").split("\\")[2:4])


def main():
    on, _ = load_rules(TABLE)
    K = {"raster": ".cra", "folder": ".clf"}
    confirmed = {(K.get(r["kind"]), r["key"]) for r in on if r["how"] == "名前"}
    ver = {r["cpg_path"]: "v" + r["format_version"] for r in csv.DictReader(io.open(PAGES, encoding="utf-8", newline=""))}
    lab = {(r["cpg_path"], r["index"]): r["a_cpg_v3"] for r in csv.DictReader(io.open(VERDICT, encoding="utf-8", newline=""))}
    ctn = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(io.open(CTN, encoding="utf-8", newline=""))}

    n_all = collections.Counter()
    n_free = collections.Counter()
    free = collections.defaultdict(list)
    works = collections.defaultdict(set)
    density0 = 0
    for r in csv.DictReader(io.open(LAYERS, encoding="utf-8", newline="")):
        e = r["ext"]
        key = (e, None) if e in (".ctn", ".ctx") else (e, r["name"])
        n_all[key] += 1
        works[key].add(work_of(r["cpg_path"]))
        if lab[(r["cpg_path"], r["index"])] == "1":
            continue
        n_free[key] += 1
        free[key].append(r)

    rows = [(".ctn", None), (".ctx", None)]
    dropped = collections.Counter()
    for key in sorted(n_free, key=lambda k: -n_free[k]):
        if len(rows) >= N_ROWS:
            break
        if key[1] is None:
            continue
        if "描き文字" in key[1]:
            dropped["名前に描き文字(Track Q)"] += 1
            continue
        if key[0] == ".clf":
            dropped["フォルダー(自身に画素が無く、名前の規則で画素が動かない。ユーザー 11-30「１」)"] += 1
            continue
        rows.append(key)
    skipped_zero = sum(1 for k in n_all if k[1] is not None and n_free[k] == 0)

    rng = random.Random(SEED)
    samples = []
    with io.open(OUT_ROWS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "show_name", "kind", "ext", "n_layers", "n_labeled_a_v3", "n_free", "n_works",
                    "prefill", "prefill_from", "sample_ids"])
        for i, key in enumerate(rows):
            show = {".ctn": "(トーンの層 全部)", ".ctx": "(テキストの層 全部 —— 名前は出しません)"}.get(key[0]) if key[1] is None else key[1]
            pre = "よい(どの頁でも除外してよい)" if key in confirmed else ""
            src = "`.clip` で同じ名前・対応する種別が確定(作者の答え 2026-11-11/12)" if pre else ""
            ids = []
            if key[0] != ".ctx":
                pool = free[key][:]
                if key[0] == ".ctn":  # 絵が白くなる濃度0 は分からないので、形のある層から(形の無い層は札あり)
                    pool = [r for r in pool if ctn[(r["cpg_path"], r["index"])]["ctn_status"] == "読めた"]
                rng.shuffle(pool)
                want = ["v4", "v5"] if {ver[r["cpg_path"]] for r in pool} >= {"v4", "v5"} else [None, None]
                used_w = set()
                for wv in want[:N_SAMPLES]:
                    for r in pool:
                        if (wv is None or ver[r["cpg_path"]] == wv) and work_of(r["cpg_path"]) not in used_w:
                            used_w.add(work_of(r["cpg_path"]))
                            sid = f"n{i:02d}{'ab'[len(ids)]}"
                            ids.append(sid)
                            samples.append((sid, i, r, ver[r["cpg_path"]]))
                            break
            w.writerow([i, show, KIND_LABEL.get(key[0], key[0]), key[0], n_all[key], n_all[key] - n_free[key],
                        n_free[key], len(works[key]), pre, src, " ".join(ids)])

    with io.open(OUT_SAMPLES, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "rank", "cpg_path", "index", "ext", "version"])
        for sid, i, r, v in samples:
            w.writerow([sid, i, r["cpg_path"], r["index"], r["ext"], v])

    tot = sum(n_all.values())
    cov = sum(n_free[k] for k in rows)
    print(f"母集団 v3 の層 {tot:,} / 札なし {sum(n_free.values()):,}")
    print(f"20行で覆う札なしの層 {cov:,} / {sum(n_free.values()):,} = {cov / sum(n_free.values()):.5f}")
    print("落とした行: " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "0") + f" / 札なしが 0 の (拡張子,名前) {skipped_zero:,}")
    print(f"見本の層 {len(samples)}(行ごと最大 {N_SAMPLES}、テキストの行は 0)")
    print(f"書いた: {OUT_ROWS} / {OUT_SAMPLES}")


if __name__ == "__main__":
    main()
