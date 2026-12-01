# -*- coding: utf-8 -*-
"""R3 段2: 腕 B0・B1・B2 の予測を、作者の答えの前に層の表だけから作って凍らせる(登録 追補2)。

B0 = 対 v6 の line_ids / sketch_ids
B1 = name_rule(下絵 → 下絵、清書 → 線画)
B2 = 下絵: sketch set の下で祖先に資料の無い候補。sketch set の候補が無い頁は B1 の下絵 / 線画: B0 の線画
入力: data/census/r3_stage2_20261201/r3_stage2_layers_20261201.csv(答え・鍵は読まない)
出力: data/census/r3_stage2_20261201/r3_stage2_arms_frozen_20261201.csv と sha256 を印字(登録に写す)
"""
import csv, hashlib, io

V = "data/census/r3_stage2_20261201"
IN = V + "/r3_stage2_layers_20261201.csv"
OUT = V + "/r3_stage2_arms_frozen_20261201.csv"


def main():
    rows = [r for r in csv.DictReader(io.open(IN, encoding="utf-8")) if r["candidate"] == "1"]
    pages = sorted({r["page_id"] for r in rows})
    out = []
    for pid in pages:
        C = [r for r in rows if r["page_id"] == pid]
        has_ss = any(r["under_sketch_set"] == "1" for r in C)
        for r in C:
            b0 = "線画" if r["in_v6_line_ids"] == "1" else "下絵" if r["in_v6_sketch_ids"] == "1" else "なし"
            b1 = {"下絵": "下絵", "清書": "線画"}.get(r["name_rule"], "なし")
            if b0 == "線画":
                b2 = "線画"
            elif has_ss:
                b2 = "下絵" if (r["under_sketch_set"] == "1" and r["ancestor_has_shiryou"] != "1") else "なし"
            else:
                b2 = "下絵" if b1 == "下絵" else "なし"
            out.append({"page_id": pid, "layer_id": r["layer_id"], "B0": b0, "B1": b1, "B2": b2,
                        "b2_source": "sketch set" if has_ss else "name_rule"})
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("層の表 sha256", hashlib.sha256(open(IN, "rb").read()).hexdigest())
    print("凍らせた予測", OUT, len(out), "行 sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
    for arm in ("B0", "B1", "B2"):
        c = {}
        for o in out:
            c[o[arm]] = c.get(o[arm], 0) + 1
        print(" ", arm, c)


if __name__ == "__main__":
    main()
