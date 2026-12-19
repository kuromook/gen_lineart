#!/usr/bin/env python
"""**Q51(黒消しの規則3 を広げる案、初期値なし)の作者の札を census の表に照らす**。

照らすもの: sha / 層の集合が画の便の一覧の層と同じ / 鍵の重複 / candidate が census の聞き取りの一覧
(`outbox/kk_rule3_hearing_candidates_20261219.csv`)と同じ / 札の層が census の黒消しの札 v2 に無い(候補は規則の外のはず)。
印字: 候補(A・B)ごとの作者の札と一言。**規則にするかの読みは Q とユーザー**(ここでは数えるだけ)。

    ./venv/bin/python tools/census/q51_author_labels_check_20261219.py <札.csv> <sha> <画の便の一覧.csv>
"""
import collections, csv, hashlib, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LIST = os.path.join(ROOT, "outbox", "kk_rule3_hearing_candidates_20261219.csv")
KK = os.path.join(C, "cpg_kuro_keshi_labels_v2_20261216.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    p, sha, order = sys.argv[1:4]
    bad = collections.Counter()
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"[Q51 の作者の札: {os.path.basename(p)}] sha256 {h[:16]}…(頼みの値と{'同じ' if h == sha else '違う'})")
    bad["sha が違う"] += h != sha
    lab = rd(p)
    keys = [(r["cpg_path"], r["index"]) for r in lab]
    bad["鍵の重複"] += len(keys) - len(set(keys))
    want = {(r["cpg_path"], r["index"]) for r in rd(order) if r["kind"] == "layer"}
    bad["画の便の層と集合が違う"] += len(set(keys) ^ want)
    cand = {(r["cpg_path"], r["index"]): r["candidate"] for r in rd(LIST)}
    bad["candidate が census の一覧と違う"] += sum(cand.get(k) != r["candidate"] for k, r in zip(keys, lab))
    kk = {(r["cpg_path"], r["index"]) for r in rd(KK)}
    bad["黒消しの札 v2 に既に在る"] += sum(k in kk for k in keys)
    print(f"    行 {len(lab)} / 画の便の層 {len(want)}")
    for c in sorted({r["candidate"] for r in lab}):
        rs = [r for r in lab if r["candidate"] == c]
        print(f"    {c} {len(rs)}: " + " / ".join(f"{k} {v}" for k, v in collections.Counter(r["author_label"] for r in rs).most_common()))
        cm = collections.Counter(r["comment"] for r in rs if r["comment"])
        if cm:
            print("      一言: " + " / ".join(f"「{k}」 {v}" for k, v in cm.most_common()))
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
