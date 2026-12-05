# -*- coding: utf-8 -*-
"""R3d: 規則 R = B2k と比べる腕 B0 の予測を、新しい頁の作者の答えの前に凍らせる(登録 config/prereg_r3d_rule_then_stat_check_20261205.md)。
規則の定義は R3c の器具 freeze_arms_r3c.rules() をそのまま使う(変えない)。印の手順(統計量)は列が届いてから別に凍らせる。
入力: data/census/r3d_20261205/r3d_layers_20261205.csv(答え・鍵は読まない)
出力: data/census/r3d_20261205/r3d_rule_frozen_20261205.csv、sha256 を印字(登録に写す)
使い方: ./venv/bin/python tools/r3/freeze_arms_r3d.py
"""
import collections, csv, io, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from freeze_arms_r3c import cands, rules, sha

V = "data/census/r3d_20261205"
NEW = V + "/r3d_layers_20261205.csv"
OUT = V + "/r3d_rule_frozen_20261205.csv"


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
