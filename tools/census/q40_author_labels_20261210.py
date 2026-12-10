#!/usr/bin/env python
"""**名前 effect の層の作者の札の表 v3 —— Q40 の作者の札 29行と、中身が同じ頁の写し 1行を足す**
(Track Q の頼み `note_q_census_q40_author_labels_20261210.md`)。

- Q の表 `q40_author_labels_20261210.csv`(30行、sha256 先頭 5f1703940782b26b)。列は v2 と同じ
- 点検: 鍵の重複 / Q40 の画の発注の一覧に在る(作者の行)/ Q31 の層の一覧(名前 effect)に在る / v2・他の作者の札の表と重ならない
- **中身が同じ頁の写し(Q が作った行)**: 写し元が同じ表の作者の行に在り札が同じ / 写し元と写し先が census の
  中身が同じ頁 v1(`content_same_pages_v1_20261210.csv`)で同じ組 / 写し先の層名が写し元と同じ(構造 DB)/ 写し先が組の新しい方でない
- **バイト同一の写し**: `page_file_copies_20261123.csv` の組の最も早い頁の作者の札を、早くない頁の同じ `layer_id` へ(層名を確かめる)。
  q34 の器具と同じ。`label_source` = 写しから(作者は見ていない)
- 出力: v3 `q_effect_author_labels_v3_20261210.csv` = v2 + Q40 の 30行 + バイト同一の写し。**v2 は書き換えない**(規律10)

**但し書き**: Q40 は Q の帯(直線・純黒)に寄せて引いた30層。割合として引用しない。

    ./venv/bin/python tools/census/q40_author_labels_20261210.py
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
IN = os.path.join(D, "q40_author_labels_20261210.csv")
SHA = "5f1703940782b26b"
V2 = os.path.join(D, "q_effect_author_labels_v2_20261210.csv")
OUT = os.path.join(D, "q_effect_author_labels_v3_20261210.csv")
DRAW = os.path.join(ROOT, "outbox", "q40_draw30_images_order_20261210.csv")
Q31 = os.path.join(ROOT, "outbox", "q31_effect_layers_a3r_order_20261125.csv")
OTHERS = [os.path.join(ROOT, "data", "census_full", "q35", "q35_author_labels_20261207.csv"),
          os.path.join(ROOT, "data", "census_full", "kk", "kk_author_labels_q36_q38_20261209.csv"),
          os.path.join(ROOT, "data", "census_full", "kk", "q39_author_labels_20261210.csv")]
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")
CS = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def main() -> int:
    print("[名前 effect の作者の札の表 v3: Q40 の 29行 + 中身が同じ頁の写し 1行(Track Q の頼み 12-10)]")
    s = hashlib.sha256(open(IN, "rb").read()).hexdigest()
    print(f"    {os.path.basename(IN)} sha256 {s[:16]}(Q の値と一致: {s.startswith(SHA)})")
    if not s.startswith(SHA):
        return 1
    key = lambda r: (r["page_path"], int(r["layer_id"]))
    q, v2 = rd(IN), rd(V2)
    auth = [r for r in q if r["label_source"] == "作者"]
    csr = [r for r in q if r["label_source"] != "作者"]
    bad = collections.Counter()
    if [*q[0]] != [*v2[0]]:
        bad["列が v2 と違う"] += 1
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    draw = {key(r) for r in rd(DRAW) if r["kind"] == "layer"}
    q31 = {key(r) for r in rd(Q31) if r.get("layer_id")}
    bad["Q40 の画の一覧に無い(作者の行)"] += sum(key(r) not in draw for r in auth)
    bad["Q31 の層の一覧に無い"] += sum(key(r) not in q31 for r in q)
    taken = {key(r) for r in v2} | {key(r) for f in OTHERS for r in rd(f)}
    bad["v2・他の作者の札の表と重なる"] += sum(key(r) in taken for r in q)
    print(f"    {len(q)} 行(作者 {len(auth)} / 写し {len(csr)})/ Q40 の画の層 {len(draw)}。札: "
          + " / ".join(f"{a}{'' if b == '作者' else '(写し)'} {n}" for (a, b), n in
                       collections.Counter((r["author_label"], r["label_source"]) for r in q).most_common()))

    c = db.connect()
    lname = lambda p, i: c.execute("select name from layers where page_path = ? and layer_id = ?", [p, int(i)]).fetchone()
    cs = {r["page_path"]: r for r in rd(CS)}
    akey = {key(r): r for r in auth}
    for r in csr:
        src = akey.get((r["copied_from_page"], int(r["layer_id"])))
        a, b = cs.get(r["page_path"], {}), cs.get(r["copied_from_page"], {})
        ok = (src is not None and src["author_label"] == r["author_label"]
              and a.get("content_group") and a.get("content_group") == b.get("content_group")
              and a.get("newest_in_group") == "0" and b.get("newest_in_group") == "1"
              and lname(r["page_path"], r["layer_id"]) == lname(r["copied_from_page"], r["layer_id"]))
        print(f"    中身が同じ頁の写し: 組 {a.get('content_group')}(写し元が新しい方 {b.get('newest_in_group') == '1'})/ 札 {r['author_label']} / 点検 {ok}")
        if not ok:
            bad["中身が同じ頁の写しが点検を通らない"] += 1

    cp = rd(COPIES)
    grp = {r["page_path"]: r for r in cp}
    members = collections.defaultdict(list)
    for r in cp:
        if r["copy_group"]:
            members[r["copy_group"]].append(r)
    why = collections.Counter()
    out_c = []
    for r in auth:
        g = grp.get(r["page_path"], {}).get("copy_group")
        if not g:
            why["組を持たない頁の層"] += 1; continue
        if grp[r["page_path"]]["earliest_in_group"] != "1":
            why["札の頁が組の最も早い頁でない(写さず)"] += 1; continue
        n0 = lname(r["page_path"], r["layer_id"])
        for m in members[g]:
            if m["page_path"] == r["page_path"]:
                continue
            if m["earliest_in_group"] == "1":
                why["写し先も最も早い頁"] += 1; continue
            n1 = lname(m["page_path"], r["layer_id"])
            if n1 is None:
                why["写し先に同じ layer_id が無い"] += 1; continue
            if n1 != n0:
                why["写し先の層名が違う"] += 1; continue
            out_c.append({**r, "page_path": m["page_path"], "copied_from_page": r["page_path"],
                          "label_source": "写しから(作者は見ていない)"})
    print(f"    バイト同一の写し: 写した行 {len(out_c)} / 写さなかった " + " / ".join(f"{a} {b}" for a, b in why.most_common()))
    bad["写し先に札が既に在る"] += sum(key(r) in taken | {key(x) for x in q} for r in out_c)
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    out = v2 + q + out_c
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(v2[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行 = v2 {len(v2)} + Q40 {len(q)} + バイト同一の写し {len(out_c)}、非公開。v2 は残した)。0 違い")
    print("    登録ごと: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["registration"] for r in out).most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
