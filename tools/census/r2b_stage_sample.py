#!/usr/bin/env python
"""**R2 の評価の便R2b: 20層**(Track R の依頼 `note_census_order_r2b_stage_sample_20261129.md`)。

登録は R の木 `config/prereg_r2_name_ngram_3class_20261117.md` 追補4(`01f5f43`)・追補5(`45c6259`)。
census は引くだけで点数を見ない。**段の推測は付けない。** 画の発注はしない(ユーザーの承認の後に R から)。

- 母集団: 追補3 の母集団(`r2a_replace_folders.py` の出力 `r2a_stage_population_v2_nofolder_20261128.csv`、46,962層。
  追補1 の門 + 構造 DB `folder` 真を外す。便A 主81・R1b 学習244・R4 30 は既に外してある)
- 門を1つ: **既に引いた層を外す** = 便R2a の20層(引き直しの後)と、引き直す前の便R2a の20層。
  念のため 便A 主81・R1b 学習244・R4 30 も当て、母集団に残っていた数を印字する(0 のはず)
- 層: `name_rule` = 清書 8 / 下絵 6 / なし 6。1作品フォルダーから各層 2層まで(この便の中で)。
  **`random.Random(1)`**。層ごとに候補を (頁, 層) で並べて混ぜ、上から取る。層の順は 清書 → 下絵 → なし。
  取った後で、同じ乱数の続きで20行を混ぜる(`r2a_stage_sample.py` と同じ手順)
- 役割の表 v3 と同じ列の行は `r2a_role_v3_rows.py --key` で別に作る

出力は `data/census_full/`(非公開・追跡しない)。
"""
import collections
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
POP = os.path.join(D, "r2a_stage_population_v2_nofolder_20261128.csv")
DRAWN = {"便R2a(引き直しの後)": os.path.join(D, "r2a_stage_hearing_key_v2_20261128.csv"),
         "便R2a(引き直しの前)": os.path.join(D, "r2a_stage_hearing_key_20261128.csv"),
         "R4 30": os.path.join(D, "r4_film_nashi_hearing_key_20261120.csv")}
TRAIN325 = os.path.join(D, "r2_train325_keys_20261128.csv")
OUT_TAB = os.path.join(D, "r2b_stage_hearing_table_20261129.csv")
OUT_KEY = os.path.join(D, "r2b_stage_hearing_key_20261129.csv")
WANT = (("清書", 8), ("下絵", 6), ("なし", 6))
CAP = 2
SEED = 1


def main() -> int:
    r = draw()
    if r is None:
        return 1
    write(r["picks"])
    return 0


def draw():
    """便R2b を引く。引き直し(`r2b_replace_filter.py`)が乱数の続きを使うので、状態ごと返す"""
    print(f"[R2 の評価の便R2b(Track R の依頼)] 種 random.Random({SEED})")
    c = db.connect()
    fol = {(p, i): bool(f) for p, i, f in c.execute("select page_path, layer_id, folder from layers").fetchall()}
    pop = list(csv.DictReader(open(POP, encoding="utf-8")))
    for x in pop:
        x["layer_id"] = int(x["layer_id"])
    print(f"    追補3 の母集団 {len(pop):,} 層(作品フォルダー {len({x['work_dir'] for x in pop})})")
    nfol = sum(fol.get((x["page_path"], x["layer_id"]), True) for x in pop)
    print(f"    点検: 母集団のうち構造 DB(11-29 の断面)で folder 真か DB に無い層 {nfol}(0 のはず)")
    if nfol:
        return None
    known = collections.defaultdict(set)
    for lab, f in DRAWN.items():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            known[lab].add((r["page_path"], int(r["layer_id"])))
    for r in csv.DictReader(open(TRAIN325, encoding="utf-8")):
        known[r["src"]].add((r["page_path"], int(r["layer_id"])))
    print("    既に引いた鍵: " + " / ".join(f"{k} {len(v)}" for k, v in known.items()))
    drop = collections.Counter()
    keep = []
    for x in pop:
        k = (x["page_path"], x["layer_id"])
        hit = [lab for lab in known if k in known[lab]]
        if hit:
            drop[hit[0]] += 1
            continue
        keep.append(x)
    print(f"    門: 既に引いた層を外す {len(pop):,} → {len(keep):,}")
    for lab in known:
        print(f"      {drop[lab]:5d}  {lab}")
    by_nr = collections.defaultdict(list)
    for x in keep:
        by_nr[x["name_rule"]].append(x)
    for nr in ("清書", "下絵", "なし", "両方当たる"):
        xs = by_nr.get(nr, [])
        print(f"      name_rule {nr:6s} 層 {len(xs):8,d} / 作品フォルダー {len({x['work_dir'] for x in xs}):4d}")

    rng = random.Random(SEED)
    picks = []
    for nr, want in WANT:
        cand = sorted(by_nr[nr], key=lambda x: (x["page_path"], x["layer_id"]))
        rng.shuffle(cand)
        per = collections.Counter()
        got, skip = [], 0
        for x in cand:
            if len(got) >= want:
                break
            if per[x["work_dir"]] >= CAP:
                skip += 1
                continue
            per[x["work_dir"]] += 1
            got.append(x)
        print(f"    層 {nr}: 候補 {len(cand):,} → 標本 {len(got)}/{want}(作品フォルダー {len(per)}、上限で飛ばした {skip})")
        assert len(got) == want
        picks += got
    rng.shuffle(picks)
    allknown = set().union(*known.values())
    assert not any((x["page_path"], x["layer_id"]) in allknown for x in picks)
    assert not any(fol[(x["page_path"], x["layer_id"])] for x in picks)
    print(f"    点検: 標本と既に引いた層の重なり 0 / 標本のフォルダー 0")
    return dict(picks=picks, rng=rng, keep=keep, by_nr=by_nr, known=known, fol=fol, con=c)


def write(picks, out_tab=OUT_TAB, out_key=OUT_KEY):

    tab_cols = ["row", "page_path", "layer_id", "layer_name", "work_dir", "year_label",
                "self_shown", "ancestors_shown", "answer", "comment"]
    with open(out_tab, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tab_cols); w.writeheader()
        for i, x in enumerate(picks, 1):
            w.writerow({**{k: x[k] for k in tab_cols if k in x}, "row": i, "answer": "", "comment": ""})
    with open(out_key, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["row", "page_path", "layer_id", "name_rule"]); w.writeheader()
        for i, x in enumerate(picks, 1):
            w.writerow(dict(row=i, page_path=x["page_path"], layer_id=x["layer_id"], name_rule=x["name_rule"]))
    hid = sum(not (x["self_shown"] == "1" and x["ancestors_shown"] == "1") for x in picks)
    print(f"    標本: 作品フォルダー {len({x['work_dir'] for x in picks})} / 非表示(自分か祖先){hid} / 20")
    print("    年代札: " + " / ".join(f"{y} {v}" for y, v in sorted(collections.Counter(x['year_label'] for x in picks).items())))
    print(f"    出力: {out_tab}\n          {out_key}")


if __name__ == "__main__":
    sys.exit(main())
