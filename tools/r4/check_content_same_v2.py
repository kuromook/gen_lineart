# -*- coding: utf-8 -*-
"""R が使った頁・使う頁を census の中身が同じ頁の列 v2 に当てる(基盤 用語集 §8b、census 12-12)。走らせる前に commit する。
読むだけ。判定は動かさない。前後の数を名前を付けて印字する(規律10)
暫定(〜12-12): R は年をまたいだ同じ頁の組で「先に使った方を残す」(r3s2_14 を残し r3c_15 を判定から外した)
v2: keep=1 残す / keep=0 外す / kept_by が在って keep が空 = 保留 / 両方空 = 組の外
出力: 標準出力 → data/census/r4_20261211/content_same_v2_check_20261212.txt
"""
import csv, hashlib

V2 = "data/census/content_same_pages_v2_20261212.csv"
SETS = [("R3 段1", "data/census/r3_stage1_20261130/r3_stage1_pages_20261130.csv"),
        ("R3 段2", "data/census/r3_stage2_20261201/r3_stage2_pages_20261201.csv"),
        ("R3c", "data/census/r3c_20261204/r3c_pages_20261204.csv"),
        ("R3d", "data/census/r3d_20261205/r3d_pages_20261205.csv"),
        ("R3f", "data/census/r3f_20261208/r3f_pages_20261208.csv")]
R4 = "data/census/r4_20261211/r4_faces_batch1.csv"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def status(r):
    if r is None:
        return "表に無い"
    if r["keep"] == "1":
        return "keep=1"
    if r["keep"] == "0":
        return "keep=0"
    return "保留" if r["kept_by"] else "組の外"


def main():
    want = open(V2[:-4] + ".sha256").read().split()[0]
    assert sha(V2) == want, "v2 の sha が納品とちがう"
    print("v2 sha256 一致:", want)
    v2 = {r["page_path"]: r for r in csv.DictReader(open(V2, encoding="utf-8"))}
    groups = {}
    for r in v2.values():
        if r["content_group"]:
            groups.setdefault(r["content_group"], []).append(r)
    sets = []
    for nm, p in SETS:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            sets.append((nm, r["page_id"], r["page_path"]))
    seen = {}
    for r in csv.DictReader(open(R4, encoding="utf-8")):
        seen.setdefault(r["page_path"], r["pc_page_id"])
    for path, pid in seen.items():
        sets.append(("R4 第1便", pid, path))
    print("\n## 集合ごと(頁)")
    for nm in [s[0] for s in SETS] + ["R4 第1便"]:
        c = {}
        for n, pid, path in sets:
            if n == nm:
                c.setdefault(status(v2.get(path)), []).append(pid)
        print("  %s: %s" % (nm, {k: len(v) for k, v in sorted(c.items())}))
        for k in ("keep=0", "保留", "表に無い"):
            for pid in c.get(k, []):
                path = [s[2] for s in sets if s[0] == nm and s[1] == pid][0]
                r = v2.get(path)
                print("    %s %s %s kept_by=%s" % (k, pid, path, r and r["kept_by"]))
    print("\n## R の頁どうしで同じ組に入るもの")
    by = {}
    for n, pid, path in sets:
        r = v2.get(path)
        if r and r["content_group"]:
            by.setdefault(r["content_group"], set()).add((n, pid, path, status(r)))
    for g, m in sorted(by.items()):
        if len({x[2] for x in m}) > 1:
            print("  組 %s(大きさ %s): %s" % (g, groups[g][0]["content_group_size"], sorted(m)))
            print("    組の keep=1:", [r["page_path"] for r in groups[g] if r["keep"] == "1"])
    print("\n## 前後(名前を付けて)")
    print("  暫定(R の「先に使った方を残す」): 先に使った r3s2_14(段2)を残し、後の r3c_15 を判定から外した(R3c 追補1)")
    for pid, path in (("r3c_15", r"F:\manuscripts\2018\toramusume1\illust20172.clip"),
                      ("r3s2_14", r"F:\manuscripts\2018\toramusume2\2\page0003.clip")):
        r = v2.get(path)
        print("  v2: %s %s → %s kept_by=%s 組 %s" % (pid, path, status(r), r and r["kept_by"], r and r["content_group"]))


if __name__ == "__main__":
    main()
