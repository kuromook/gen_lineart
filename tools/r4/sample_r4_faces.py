# -*- coding: utf-8 -*-
"""R4 第1便の30面を引く(登録 config/prereg_r4_shade_vs_face_20261210.md)。走らせる前に commit する。
PC の面の表 v1 の行を選ぶだけ(新しい列は作らない)。門ごとに落とした数を理由別に印字(規律9)
門: 1 面積 >= 6000 / 2 中身が同じ組の古い方 pc3f_11 / 3 塗りの種類 トーン・ベタだけ(墨の塗り = 名前の推しを外す)/ 4 PC16 で作者に見せた20面
引き方: より前 21・2023b 以降 9、1頁から2面まで、seed 20261210(第1便)。足りなければ足りないまま
第2便以降: --batch N --seed S。門5 = 前の便で引いた面を外す。id は bN_NN
出力: data/census/r4_20261211/r4_faces_batch1.csv(と sha256 の印字)
使い方: ./venv/bin/python tools/r4/sample_r4_faces.py | tee data/census/r4_20261211/r4_sample_log.txt
"""
import argparse, collections, csv, hashlib, json, os, random

SRC = "../lineart-panel-cut/data/pc16/face_table_v1_20261210.jsonl"
SRC_SHA = "4d4dbf693368ba04031a00e9df55d66db06e94c182a467bf3816148e5940d2b1"
PC_CHECK = "../lineart-panel-cut/data/pc16/check/pc16_check_list.csv"
OUTD = "data/census/r4_20261211"
WANT = {"pre2023b": 21, "2023b+": 9}
KINDS = {"トーン", "ベタ(塗りつぶし層)"}
OLD_OF_PAIR = "pc3f_11"
SEED = 20261210
PER_PAGE = 2


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key(r):
    return (r["pc_page_id"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["panel_comp_idx"]), int(r["comp_idx"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    prev = set()  # 前の便で引いた面(門5)
    for b in range(1, a.batch):
        for r in csv.DictReader(open(OUTD + "/r4_faces_batch%d.csv" % b, encoding="utf-8")):
            prev.add((r["pc_page_id"], int(r["layer_id"]), int(r["panel_layer_id"]), int(r["panel_comp_idx"]), int(r["comp_idx"])))
    assert sha(SRC) == SRC_SHA, "面の表の sha がちがう"
    print("面の表 v1 sha256 一致:", SRC_SHA)
    shown = set()
    for r in csv.DictReader(open(PC_CHECK, encoding="utf-8")):
        shown.add((r["page_id"], int(r["layer"]), int(r["comp"]), int(r["area"])))
    assert len(shown) == 20
    drop, n_all, pool = collections.Counter(), 0, collections.defaultdict(list)
    hit_shown = 0
    for l in open(SRC, encoding="utf-8"):
        r = json.loads(l)
        n_all += 1
        if r["area"] < 6000:
            drop["1 面積 < 6000"] += 1
            continue
        if r["pc_page_id"] == OLD_OF_PAIR:
            drop["2 中身が同じ組の古い方 pc3f_11"] += 1
            continue
        if r["fill_kind"] not in KINDS:
            drop["3 塗りの種類 " + r["fill_kind"]] += 1
            continue
        if (r["pc_page_id"], r["layer_id"], r["comp_idx"], r["area"]) in shown:
            drop["4 PC16 で作者に見せた面"] += 1
            hit_shown += 1
            continue
        if key(r) in prev:
            drop["5 前の便で引いた面"] += 1
            continue
        pool[r["era"]].append(r)
    print("行 %d。門で落とした(理由別): %s" % (n_all, dict(sorted(drop.items()))))
    # 見せた20面のうち墨の塗り1面(f15)は門3で先に落ちる
    print("  門4 で当たった見せた面 %d(残りは先の門で落ちた)" % hit_shown)
    for era in WANT:
        c = collections.Counter(r["fill_kind"] for r in pool[era])
        print("  母集団 %s: 面 %d(%s)・頁 %d・作品 %d" % (era, len(pool[era]), dict(c), len({r["pc_page_id"] for r in pool[era]}),
                                               len({r["work"] for r in pool[era]})))
    print("便 %d・seed %d" % (a.batch, a.seed))
    rng = random.Random(a.seed)
    out = []
    for era, n in WANT.items():
        P = sorted(pool[era], key=key)
        rng.shuffle(P)
        per, got = collections.Counter(), []
        for r in P:
            if len(got) == n:
                break
            if per[r["pc_page_id"]] >= PER_PAGE:
                continue
            per[r["pc_page_id"]] += 1
            got.append(r)
        print("引いた %s: %d / %d(頁 %d)" % (era, len(got), n, len(per)))
        out += got
    os.makedirs(OUTD, exist_ok=True)
    p = OUTD + "/r4_faces_batch%d.csv" % a.batch
    cols = ["id", "pc_page_id", "page_path", "era", "work", "fill_kind", "layer_id", "panel_layer_id", "panel_comp_idx",
            "comp_idx", "area", "bbox", "panel_box_yyxx", "touches_panel_edge", "island_n_panels"]
    with open(p, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(cols)
        for i, r in enumerate(out, 1):
            w.writerow([("s%02d" if a.batch == 1 else "b%d_%%02d" % a.batch) % i] + [json.dumps(r[c]) if isinstance(r[c], list) else r[c] for c in cols[1:]])
    print("内訳:", dict(collections.Counter((r["era"], r["fill_kind"]) for r in out)))
    print("作品:", dict(collections.Counter(r["work"] for r in out)))
    print("sha256", p, sha(p))


if __name__ == "__main__":
    main()
