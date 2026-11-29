#!/usr/bin/env python
"""**R2 の評価の便R2c: 20層**(Track R の依頼 `note_census_order_r2c_stage_sample_20261129.md`。登録 R2 追補4・6、
便R2b が判定の行 38 で 40 に届かず判定保留のため、追補4 のとおり次の便)。

census は引くだけで点数を見ない。**段の推測は付けない。** 画の発注はしない(ユーザーの承認の後に R から)。

- 母集団: 追補3 の母集団(`r2a_stage_population_v2_nofolder_20261128.csv`、46,962層)
- 門 7(追補6): `v_layer_kind` が raster でない層を外す(便R2b の引き直しと同じ門)
- 門: 既に引いた層を外す = 便R2a(引き直しの前・後)/ 便R2b(引き直しの前・後)/ R4 30 / 便A 主81・R1b 学習244
- 層: `name_rule` = 清書 8 / 下絵 6 / なし 6。1作品フォルダーから各層 2層まで(この便の中で)。
  **`random.Random(2)`**。手順は便R2b(`r2b_stage_sample.draw()`)と同じ: 層ごとに候補を (頁, 層) で並べて混ぜ、上から取る。
  層の順は 清書 → 下絵 → なし。取った後で、同じ乱数の続きで20行を混ぜる
- 表と鍵の書き方は `r2b_stage_sample.write()`。v3 と同じ列の行は `r2a_role_v3_rows.py --key` で作る

出力は `data/census_full/`(非公開・追跡しない)。
"""
import collections
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import r2b_stage_sample as S  # noqa: E402

D = S.D
DRAWN = {"便R2a(引き直しの後)": os.path.join(D, "r2a_stage_hearing_key_v2_20261128.csv"),
         "便R2a(引き直しの前)": os.path.join(D, "r2a_stage_hearing_key_20261128.csv"),
         "便R2b(引き直しの後)": os.path.join(D, "r2b_stage_hearing_key_v2_20261129.csv"),
         "便R2b(引き直しの前)": os.path.join(D, "r2b_stage_hearing_key_20261129.csv"),
         "R4 30": os.path.join(D, "r4_film_nashi_hearing_key_20261120.csv")}
OUT_TAB = os.path.join(D, "r2c_stage_hearing_table_20261129.csv")
OUT_KEY = os.path.join(D, "r2c_stage_hearing_key_20261129.csv")
SEED = 2


def main() -> int:
    print(f"[R2 の評価の便R2c(Track R の依頼)] 種 random.Random({SEED})")
    c = db.connect()
    fol = {(p, i): bool(f) for p, i, f in c.execute("select page_path, layer_id, folder from layers").fetchall()}
    kind = {(p, i): k for p, i, k in c.execute("select page_path, layer_id, v_layer_kind from v_layer_kind").fetchall()}
    pop = list(csv.DictReader(open(S.POP, encoding="utf-8")))
    for x in pop:
        x["layer_id"] = int(x["layer_id"])
    print(f"    追補3 の母集団 {len(pop):,} 層(作品フォルダー {len({x['work_dir'] for x in pop})})")
    nfol = sum(fol.get((x["page_path"], x["layer_id"]), True) for x in pop)
    print(f"    点検: 母集団のうち folder 真か構造 DB に無い層 {nfol}(0 のはず)")
    if nfol:
        return 1

    k_of = lambda x: kind[(x["page_path"], x["layer_id"])]  # noqa: E731
    ras = [x for x in pop if k_of(x) == "raster"]
    print(f"    門 7: raster でない層を外す {len(pop):,} → {len(ras):,}(外した {len(pop) - len(ras):,}: "
          + " / ".join(f"{a} {b:,}" for a, b in collections.Counter(k_of(x) for x in pop if k_of(x) != "raster").most_common()) + ")")
    for nr in ("清書", "下絵", "なし", "両方当たる"):
        a = sum(x["name_rule"] == nr for x in pop)
        b = sum(x["name_rule"] == nr for x in ras)
        print(f"      name_rule {nr:6s} {a:8,d} → {b:8,d}")

    known = collections.defaultdict(set)
    for lab, f in DRAWN.items():
        for r in csv.DictReader(open(f, encoding="utf-8")):
            known[lab].add((r["page_path"], int(r["layer_id"])))
    for r in csv.DictReader(open(S.TRAIN325, encoding="utf-8")):
        known[r["src"]].add((r["page_path"], int(r["layer_id"])))
    print("    既に引いた鍵: " + " / ".join(f"{k} {len(v)}" for k, v in known.items()))
    drop = collections.Counter()
    keep = []
    for x in ras:
        k = (x["page_path"], x["layer_id"])
        hit = [lab for lab in known if k in known[lab]]
        if hit:
            drop[hit[0]] += 1
            continue
        keep.append(x)
    print(f"    門: 既に引いた層を外す {len(ras):,} → **{len(keep):,}**(最初に当たった鍵で数える)")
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
    for nr, want in S.WANT:
        cand = sorted(by_nr[nr], key=lambda x: (x["page_path"], x["layer_id"]))
        rng.shuffle(cand)
        per = collections.Counter()
        got, skip = [], 0
        for x in cand:
            if len(got) >= want:
                break
            if per[x["work_dir"]] >= S.CAP:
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
    assert all(k_of(x) == "raster" for x in picks)
    cap = collections.Counter((x["name_rule"], x["work_dir"]) for x in picks)
    print(f"    点検: 既に引いた層との重なり 0 / raster でない 0 / フォルダー 0 / (層, 作品フォルダー) の最大 {max(cap.values())}")
    S.write(picks, OUT_TAB, OUT_KEY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
