# -*- coding: utf-8 -*-
"""R3f: 規則 R = B2k(R3d と同じ) と比べる腕 B0 の予測を、新しい頁の作者の答えの前に凍らせる(登録 config/prereg_r3f_beta_split_20261208.md)。
規則の定義は R3c の器具 freeze_arms_r3c.rules() をそのまま使う(変えない)。印 β は R3d の17頁で凍らせ済み(r3f_marks_frozen_20261208.json)。
入力: data/census/r3f_20261208/r3f_layers_20261208.csv(答え・鍵は読まない)
出力: data/census/r3f_20261208/r3f_rule_frozen_20261208.csv、sha256 を印字(登録に写す)
使い方: ./venv/bin/python tools/r3/freeze_arms_r3f.py
"""
import collections, csv, io, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import cands, rules, sha

V = "data/census/r3f_20261208"
NEW = V + "/r3f_layers_20261208.csv"
OUT = V + "/r3f_rule_frozen_20261208.csv"


def main():
    out = []
    for pid, C in sorted(cands(NEW).items()):
        for r, (b0, b2, b2k, src) in zip(C, rules(C)):
            out.append({"page_id": pid, "layer_id": r["layer_id"], "B0": b0, "R": b2k, "b2_source": src})
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("層の表 sha256", sha(NEW))
    print("凍らせた予測", OUT, len(out), "行", len({o["page_id"] for o in out}), "頁 sha256", sha(OUT))
    for arm in ("B0", "R"):
        print("  %-2s %s" % (arm, dict(collections.Counter(o[arm] for o in out))))
    print("  b2_source", dict(collections.Counter(o["b2_source"] for o in out)))


if __name__ == "__main__":
    main()
