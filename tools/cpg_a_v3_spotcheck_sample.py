# -*- coding: utf-8 -*-
"""`.cpg` の a v3 の抜き取り目視(ユーザー 2026-11-30「抜き取りでレイヤが判定とあっているか目視確認出来るUIは欲しい」)。
抜き取る層を決める。**絵は作らない**(絵は census 経由で抽出側へ。ユーザーの承認 2026-11-30「この案で頼む」)。

選び方(数を見る前に書く。規律9):
  組 = 判定の理由5つ(札あり)+ 札なし2つ(`.cra` 描いた画素あり / `.ctn` 形あり)= 7組。組ごとに 7層、計 49層
  (画像二択の1回の上限 50 の内。作者の聞き取りの上限の決まりに合わせる)。
  組の中は版4・版5 を交互に取る(片方が尽きたら残りから)。同じ頁から2層は取らない(組の中でも組をまたいでも)。
  恒久除外(census `author_exclusions.csv`)の頁と同じフォルダーの `.cpg` は外す(数を印字)。
  札なしの組は `.ctx`(名前を出さない)・`.clf`(フォルダー)・小さな種別を入れない —— 目視で比べる絵のある層だけ。
  並びは seed 固定の乱数。**画面には判定を出さない**(ユーザー「隠して問う」)。判定は鍵の表にだけ残す。
"""
import collections
import csv
import io
import ntpath
import random

VERDICT = "data/comicstudio/cpg_a_verdict_v3_20261129.csv"
PAGES = "data/comicstudio/comicstudio_v3_pages_20261128.csv"
LAYERS = "data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv"
CTN = "data/census/cs_ctn_shape_columns_20261129/cs_ctn_shape_columns_PRIVATE_20261129.csv"
EXCL = "../lineart-census/data/census_full/author_exclusions.csv"
OUT = "data/comicstudio/cpg_a_v3_spotcheck_sample_PRIVATE_20261130.csv"
SEED = 20261130
PER = 7
STRATA = ["空: タイルが無い", "空: 描いた画素0", "型紙のしみ", "空(トーン): タイルが無い", "空(トーン): 形の画素0",
          "札なし: .cra 描いた画素あり", "札なし: .ctn 形あり"]


def main():
    ver = {r["cpg_path"]: "v" + r["format_version"]
           for r in csv.DictReader(io.open(PAGES, encoding="utf-8", newline=""))}
    excl_dirs = {ntpath.dirname(r["page_path"]).lower()
                 for r in csv.DictReader(io.open(EXCL, encoding="utf-8", newline=""))}
    lay = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(io.open(LAYERS, encoding="utf-8", newline=""))}
    ctn = {(r["cpg_path"], r["index"]): r for r in csv.DictReader(io.open(CTN, encoding="utf-8", newline=""))}

    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    gated = collections.Counter()
    for r in csv.DictReader(io.open(VERDICT, encoding="utf-8", newline="")):
        k = (r["cpg_path"], r["index"])
        if r["reason"]:
            s = r["reason"]
        elif r["ext"] == ".cra" and lay[k]["cra_status"] == "読めた" and lay[k]["n_px"] not in ("", "0"):
            s = "札なし: .cra 描いた画素あり"
        elif r["ext"] == ".ctn" and ctn[k]["ctn_status"] == "読めた" and ctn[k]["ctn_n_px"] not in ("", "0"):
            s = "札なし: .ctn 形あり"
        else:
            continue
        d = ntpath.dirname(r["cpg_path"]).lower()
        if any(d == e or d.startswith(e + "\\") or e.startswith(d + "\\") for e in excl_dirs):
            gated[s] += 1
            continue
        pool[s][ver[r["cpg_path"]]].append(r)

    rng = random.Random(SEED)
    used_pages = set()
    rows = []
    print(f"seed {SEED} / 組ごと {PER} 層 / 恒久除外の門で外した層: " + (", ".join(f"{k} {v:,}" for k, v in gated.items()) or "0"))
    for s in STRATA:
        lists = {v: rng.sample(pool[s][v], len(pool[s][v])) for v in ("v4", "v5")}
        got, turn = [], 0
        while len(got) < PER and any(lists.values()):
            v = ("v4", "v5")[turn % 2]
            turn += 1
            if not lists[v]:
                continue
            r = lists[v].pop()
            if r["cpg_path"] in used_pages:
                turn -= 1  # 同じ版からもう一度引く
                continue
            used_pages.add(r["cpg_path"])
            got.append((v, r))
        avail = " / ".join(f"{v} {len(pool[s][v]):,}" for v in ("v4", "v5"))
        took = collections.Counter(v for v, _ in got)
        print(f"  {s:<24} 在る {avail:<22} 取った {len(got)}(v4 {took['v4']} / v5 {took['v5']})")
        rows += [(s, v, r) for v, r in got]

    order = list(range(len(rows)))
    rng.shuffle(order)
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "cpg_path", "index", "ext", "version", "stratum", "a_cpg_v3"])
        for i, j in enumerate(order):
            s, v, r = rows[j]
            w.writerow([f"cs{i + 1:02d}", r["cpg_path"], r["index"], r["ext"], v, s, r["a_cpg_v3"]])
    print(f"計 {len(rows)} 層・{len(used_pages)} 頁。書いた: {OUT}")


if __name__ == "__main__":
    main()
