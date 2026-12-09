#!/usr/bin/env python
"""**名前 effect の層の作者の札の表 v2 —— Q34 の作者の答え 20行を足す**(Track Q の頼み `note_q_census_q34_author_labels_20261210.md`。
ユーザー 12-10「1 を済ませてから 2 に進む」= Q34 の答えが census に渡っていない漏れを埋める)。

- Q の表 `q34_author_labels_20261210.csv`(20行、sha256 先頭 58ab8c5f93041a53)。列は `q_effect_author_labels_20261128.csv` と同じ
- 点検: 鍵の重複 / Q34 の画の一覧に在る / Q31 の層の一覧(名前 effect)に在る / 他の作者の札の表(名前 effect v1・Q35・Q36〜Q38・Q39)と重ならない
- 写し: `page_file_copies_20261123.csv` で組を持つ頁なら、黒消しと同じく組の最も早い頁の札を早くない頁の同じ `layer_id` へ写す
  (層名が同じことを構造 DB で確かめる)。`copied_from_page`・`label_source` = 写しから(作者は見ていない)
- 出力: v2 `q_effect_author_labels_v2_20261210.csv` = v1 の 83行 + Q34 の 20行 + 写し。**v1 は書き換えない**(規律10)

**但し書き**: 群に寄せて引いた行(直線 ≥ .97 8・< .97 6・薄い層 6)。割合として引用しない。

    ./venv/bin/python tools/census/q34_author_labels_20261210.py
"""
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "q31")
IN = os.path.join(D, "q34_author_labels_20261210.csv")
SHA = "58ab8c5f93041a53"
V1 = os.path.join(D, "q_effect_author_labels_20261128.csv")
OUT = os.path.join(D, "q_effect_author_labels_v2_20261210.csv")
DRAW = os.path.join(ROOT, "outbox", "q34_draw20_images_order_20261129.csv")
Q31 = os.path.join(ROOT, "outbox", "q31_effect_layers_a3r_order_20261125.csv")
OTHERS = [os.path.join(ROOT, "data", "census_full", "q35", "q35_author_labels_20261207.csv"),
          os.path.join(ROOT, "data", "census_full", "kk", "kk_author_labels_q36_q38_20261209.csv"),
          os.path.join(ROOT, "data", "census_full", "kk", "q39_author_labels_20261210.csv")]
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def main() -> int:
    print("[名前 effect の作者の札の表 v2: Q34 の 20行を足す(Track Q の頼み 12-10)]")
    s = hashlib.sha256(open(IN, "rb").read()).hexdigest()
    print(f"    {os.path.basename(IN)} sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    key = lambda r: (r["page_path"], int(r["layer_id"]))
    q, v1 = rd(IN), rd(V1)
    bad = collections.Counter()
    if [*q[0]] != [*v1[0]]:
        bad["列が v1 と違う"] += 1
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    draw = {key(r) for r in rd(DRAW) if r["kind"] == "layer"}
    q31 = {key(r) for r in rd(Q31) if r.get("layer_id")}
    bad["Q34 の画の一覧に無い"] += sum(key(r) not in draw for r in q)
    bad["Q31 の層の一覧に無い"] += sum(key(r) not in q31 for r in q)
    bad["label_source が作者でない"] += sum(r["label_source"] != "作者" for r in q)
    taken = {key(r) for r in v1} | {key(r) for f in OTHERS for r in rd(f)}
    bad["他の作者の札の表と重なる"] += sum(key(r) in taken for r in q)
    print(f"    {len(q)} 行 / Q34 の画の層 {len(draw)} / Q31 の層 {len(q31):,}。札: "
          + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in q).most_common()))

    cp = rd(COPIES)
    grp = {r["page_path"]: r for r in cp}
    members = collections.defaultdict(list)
    for r in cp:
        if r["copy_group"]:
            members[r["copy_group"]].append(r)
    c = db.connect()
    why = collections.Counter()
    out_c = []
    for r in q:
        g = grp.get(r["page_path"], {}).get("copy_group")
        if not g:
            why["組を持たない頁の層"] += 1; continue
        if grp[r["page_path"]]["earliest_in_group"] != "1":
            why["札の頁が組の最も早い頁でない(写さず)"] += 1; continue
        n0 = c.execute("select name from layers where page_path = ? and layer_id = ?", [r["page_path"], int(r["layer_id"])]).fetchone()
        for m in members[g]:
            if m["page_path"] == r["page_path"]:
                continue
            if m["earliest_in_group"] == "1":
                why["写し先も最も早い頁"] += 1; continue
            n1 = c.execute("select name from layers where page_path = ? and layer_id = ?", [m["page_path"], int(r["layer_id"])]).fetchone()
            if n1 is None:
                why["写し先に同じ layer_id が無い"] += 1; continue
            if n1 != n0:
                why["写し先の層名が違う"] += 1; continue
            out_c.append({**r, "page_path": m["page_path"], "copied_from_page": r["page_path"],
                          "label_source": "写しから(作者は見ていない)"})
    print(f"    写し: 写した行 {len(out_c)} / 写さなかった " + " / ".join(f"{a} {b}" for a, b in why.most_common()))
    bad["写し先に作者の札が既に在る"] += sum(key(r) in taken for r in out_c)
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    out = v1 + q + out_c
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(v1[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行 = v1 {len(v1)} + Q34 {len(q)} + 写し {len(out_c)}、非公開。v1 は残した)。0 違い")
    print("    登録ごと: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["registration"] for r in out).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
