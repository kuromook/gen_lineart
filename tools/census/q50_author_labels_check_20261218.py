#!/usr/bin/env python
"""**Q50 の作者の札(.cpg、頁ごとの裁定。機械の札を初期値にした便)を census の表に照らす**
(Track Q `note_q_census_q50_b01_cpg_author_labels_20261218.md`。扱いはユーザー 12-18「そのまま正解にする」)。

点検(食い違いは止まる): sha256 / 層の集合が画の便の一覧の層と同じ / 鍵の重複 / `machine_source` = ruling の行が
census の裁定の札(黒消し v2・描き文字 v1・背面処理 v1)に在り `machine_label` がその札と同じ / 裁定の札に在る層は全部 ruling。
印字(止まらない): 作者の札の数、裁定の札と作者の札の食い違い(`分からない` は食い違いと別に数える)、
非表示の層の札、`prefill_kept`(初期値つきの便なので的中率に使わない)。

    ./venv/bin/python tools/census/q50_author_labels_check_20261218.py <札.csv> <頼みの sha256> <画の便の一覧.csv>
"""
import collections
import glob
import csv
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
RULED = {
    "黒消し v2": (os.path.join(C, "cpg_kuro_keshi_labels_v2_20261216.csv"), "黒消し"),
    "描き文字 v1": (os.path.join(C, "cpg_kakimoji_labels_v1_20261215.csv"), "描き文字・動きの線"),
    "背面処理 v1": (os.path.join(C, "cpg_back_tone_labels_v1_20261212.csv"), None),
}


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    p, sha, order = sys.argv[1:4]
    bad = collections.Counter()
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"[Q50 の作者の札: {os.path.basename(p)}] sha256 {h[:16]}…(頼みの値と{'同じ' if h == sha else '違う'})")
    bad["sha が頼みと違う"] += h != sha
    lab = rd(p)
    keys = [(r["cpg_path"], r["index"]) for r in lab]
    bad["鍵の重複"] += len(keys) - len(set(keys))
    want = {(r["cpg_path"], r["index"]) for r in rd(order) if r["kind"] == "layer"}
    bad["画の便の層と集合が違う"] += len(set(keys) ^ want)
    print(f"    行 {len(lab)} / 画の便の層 {len(want)}")
    print("    作者の札: " + " / ".join(f"{k} {n}" for k, n in collections.Counter(r["author_label"] for r in lab).most_common()))
    ruled = {}
    for nm, (f, lb) in RULED.items():
        for r in rd(f):
            k = (r["cpg_path"], r["index"])
            if k in want:
                ruled[k] = (nm, lb or r.get("label", ""), r.get("hidden_self_or_ancestor", ""))
    print("    裁定の札に在る層: " + (" / ".join(f"{k} {n}" for k, n in collections.Counter(v[0] for v in ruled.values()).items()) or "0"))
    cmp = collections.Counter()
    src = collections.Counter()
    me = os.path.basename(p)
    prior = {}
    for f in sorted(glob.glob(os.path.join(C, "author_labels", "*.csv"))):
        if os.path.basename(f) == me:
            continue
        for r in rd(f):
            prior[(r["cpg_path"], r["index"])] = r["author_label"]
    for r in lab:
        k = (r["cpg_path"], r["index"])
        if r["machine_source"] == "ruling":
            if k not in ruled:
                bad["ruling なのに census の裁定の札に無い"] += 1
                continue
            bad["機械の札が census の裁定の札と違う"] += r["machine_label"] != ruled[k][1]
        elif r["machine_source"] == "author":
            # 初期値が前の聞き取りの作者の札(便6 から。Q が裁定の札より先に引いた)。前の札が census に在り機械の札と同じかを見る
            pa = prior.get(k)
            if pa is None:
                bad["author なのに前の作者の札が census に無い"] += 1
            else:
                bad["機械の札が前の作者の札と違う"] += r["machine_label"] != pa
                src["前の作者の札(" + ("裁定の札にも在る" if k in ruled else "裁定の札に無い") + ")"] += 1
        elif k in ruled:
            bad["裁定の札に在るのに ruling でない"] += 1
        if k in ruled:
            a = r["author_label"]
            cmp[f"{ruled[k][0]} × 作者 " + ("同じ" if a == ruled[k][1] else ("分からない" if a == "分からない" else f"違う({a})"))] += 1
            if ruled[k][2] == "1":
                cmp[f"{ruled[k][0]} の非表示の層 × 作者 {a}"] += 1
    if src:
        print("    初期値の出所が author の行: " + " / ".join(f"{k} {n}" for k, n in src.items()))
    print("    裁定の札と作者: " + (" / ".join(f"{k} {n}" for k, n in sorted(cmp.items())) or "0"))
    print("    prefill_kept(的中率に使わない): " + " / ".join(f"{k or '空'} {n}" for k, n in sorted(collections.Counter(r['prefill_kept'] for r in lab).items())))
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
