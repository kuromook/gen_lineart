#!/usr/bin/env python
"""**便R2b の raster でない層の引き直し**(Track R の依頼 `note_census_order_r2b_replace_filter_20261129.md`、登録 R2 追補6、
答えの前・画の前)。

- 門を1つ足す: `v_layer_kind` が raster でない層を外す。**母集団の前後の数を `name_rule` ごと・種別ごとに印字する**
- 便R2b を `r2b_stage_sample.draw()` で引き直し(同じ種・同じ手順。前の鍵と一致することを確かめる)、
  **その乱数の続き**で、raster でない行だけを、同じ `name_rule` の raster の層から引き直す
  (候補は (頁, 層) で並べて混ぜ、上から取る。既に引いた層と便R2b の20層を除く。
  1作品フォルダー各層 2層の上限は、残す19層と合わせて数える)
- 20行の順は混ぜ直さず、その行だけ入れ替える。行ごとに `r2b_v1`(残す / 引き直し)を鍵に書く
- 出力は `_v2`(前の表は消さない)。v3 と同じ列の行は `r2a_role_v3_rows.py --key` で作る
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csv  # noqa: E402
import r2b_stage_sample as S  # noqa: E402

D = S.D
OUT_TAB = os.path.join(D, "r2b_stage_hearing_table_v2_20261129.csv")
OUT_KEY = os.path.join(D, "r2b_stage_hearing_key_v2_20261129.csv")


def main() -> int:
    print("[便R2b の raster でない層の引き直し(R2 追補6)]")
    r = S.draw()
    if r is None:
        return 1
    picks, rng, keep, by_nr, known, con = r["picks"], r["rng"], r["keep"], r["by_nr"], r["known"], r["con"]
    old = [(x["page_path"], int(x["layer_id"])) for x in csv.DictReader(open(S.OUT_KEY, encoding="utf-8"))]
    same = [(x["page_path"], x["layer_id"]) for x in picks] == old
    print(f"    点検: 引き直した便R2b が前の鍵と並びまで一致: {same}")
    if not same:
        return 1
    kind = {(p, i): k for p, i, k in con.execute("select page_path, layer_id, v_layer_kind from v_layer_kind").fetchall()}

    print("\n    門 7(追補6): v_layer_kind が raster でない層を外す")
    by_k = collections.Counter(kind[(x["page_path"], x["layer_id"])] for x in keep)
    print("      種別ごと(既に引いた層を外した後の母集団): " + " / ".join(f"{a} {b:,}" for a, b in by_k.most_common()))
    ras = [x for x in keep if kind[(x["page_path"], x["layer_id"])] == "raster"]
    print(f"      {len(keep):,} → **{len(ras):,} 層**(外した {len(keep) - len(ras):,})")
    for nr in ("清書", "下絵", "なし"):
        a = sum(x["name_rule"] == nr for x in keep)
        b = sum(x["name_rule"] == nr for x in ras)
        ks = collections.Counter(kind[(x["page_path"], x["layer_id"])] for x in keep if x["name_rule"] == nr)
        print(f"      name_rule {nr:4s} {a:8,d} → {b:8,d}(外した " + " / ".join(f"{k} {v}" for k, v in ks.most_common() if k != "raster") + ")")

    bad = [i for i, x in enumerate(picks) if kind[(x["page_path"], x["layer_id"])] != "raster"]
    print(f"\n    便R2b の20層のうち raster でない層 {len(bad)}: "
          + ", ".join(f"行 {i + 1}({kind[(picks[i]['page_path'], picks[i]['layer_id'])]}・{picks[i]['name_rule']})" for i in bad))
    drawn = {(x["page_path"], x["layer_id"]) for x in picks}
    new = list(picks)
    src = ["残す"] * len(picks)
    for i in bad:
        nr = picks[i]["name_rule"]
        per = collections.Counter(x["work_dir"] for j, x in enumerate(new) if x["name_rule"] == nr and j != i)
        cand = sorted((x for x in ras if x["name_rule"] == nr and (x["page_path"], x["layer_id"]) not in drawn),
                      key=lambda x: (x["page_path"], x["layer_id"]))
        rng.shuffle(cand)
        skip = 0
        got = None
        for x in cand:
            if per[x["work_dir"]] >= S.CAP:
                skip += 1
                continue
            got = x
            break
        assert got is not None
        print(f"      行 {i + 1}: {nr} の raster の候補 {len(cand):,}(既に引いた層と便R2b の20層を除く)→ 1(上限で飛ばした {skip})")
        new[i], src[i] = got, "引き直し"
        drawn.add((got["page_path"], got["layer_id"]))
    allknown = set().union(*known.values())
    assert not any((x["page_path"], x["layer_id"]) in allknown for x in new)
    assert all(kind[(x["page_path"], x["layer_id"])] == "raster" for x in new)
    assert not any(r["fol"][(x["page_path"], x["layer_id"])] for x in new)
    cap = collections.Counter((x["name_rule"], x["work_dir"]) for x in new)
    print(f"    点検: 20層とも raster / フォルダー 0 / 既に引いた層との重なり 0 / (層, 作品フォルダー) の最大 {max(cap.values())}")
    print("    層: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(x["name_rule"] for x in new).most_common()))
    S.write(new, OUT_TAB, OUT_KEY)
    # 鍵に残す / 引き直しの印を足す
    rows = list(csv.DictReader(open(OUT_KEY, encoding="utf-8")))
    with open(OUT_KEY, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) + ["r2b_v1"]); w.writeheader()
        for row, s_ in zip(rows, src):
            w.writerow({**row, "r2b_v1": s_})
    return 0


if __name__ == "__main__":
    sys.exit(main())
