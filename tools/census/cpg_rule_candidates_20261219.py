#!/usr/bin/env python
"""**.cpg の札の規則の候補を集計する(ユーザー 2026-12-19 の問い。規則にはしない)**

1. 黒消しの規則3 を「頁の根の直下」へ広げる案: 名前が `レイヤー` に完全一致する、フォルダーでない、
   親が無い(`parent_index` 空 = 頁の根の直下)層。今の規則3(フォルダー `前面処理` の直下)と並べる。
2. 名前 `背景` の層(完全一致): 頁の何割に在るか・親・兄弟の中の位置・形式・白の割合・空。
どちらも作者の札(census に在る .cpg の作者の札の表 全部。同じ層が複数の表に在れば後の表)を並べる。
**作者の札は Q が選んで聞いた層で、母集団の割合ではない**(聞いた層の中の数として読む)。
画素の数は抽出側の器具の数(cs_v3 v2)で、見た目の色ではない。

    ./venv/bin/python tools/census/cpg_rule_candidates_20261219.py
"""
import collections, csv, glob, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
A4 = os.path.join(C, "cpg_a_verdict_v4_20261201.csv")
COPIES = os.path.join(C, "cpg_page_file_copies_v1_20261213.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main():
    L = rd(LAY)
    idx = {(r["cpg_path"], r["index"]): r for r in L}
    a4 = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(A4)}
    late = {r["cpg_path"] for r in rd(COPIES) if r["copy_group"] and r["earliest_in_group"] == "0"}
    pages = {r["cpg_path"] for r in L}
    lab = {}
    files = sorted(glob.glob(os.path.join(C, "author_labels", "*.csv")))
    for f in files:
        for r in rd(f):
            lab[(r["cpg_path"], r["index"])] = (r["author_label"], r.get("comment", ""))
    print(f"[.cpg の札の規則の候補] 頁 {len(pages):,} / 層の行 {len(L):,} / 作者の札の表 {len(files)}本・札の層 {len(lab)}")

    def hidden(r):
        h, p, seen = r["visible"] == "0", r["parent_index"], set()
        while p and p not in seen:
            seen.add(p)
            a = idx.get((r["cpg_path"], p))
            if not a:
                break
            h |= a["visible"] == "0"
            p = a["parent_index"]
        return h

    def empty(r):
        return r["ext"] == ".cra" and (r["cra_status"] != "読めた" or r["n_px_canvas"] in ("", "0"))

    def parent_name(r):
        if not r["parent_index"]:
            return "(頁の根)"
        return idx.get((r["cpg_path"], r["parent_index"]), {}).get("name", "(親が表に無い)")

    def year(p):
        return p.split("\\")[2]

    def show(title, rows):
        print(f"\n  {title}: 層 {len(rows):,} / 頁 {len({r['cpg_path'] for r in rows}):,}")
        if not rows:
            return
        print("    形式: " + " ".join(f"{k} {v}" for k, v in collections.Counter(r["ext"] for r in rows).most_common()))
        print(f"    空(.cra で読めない・画布の内の画素 0) {sum(map(empty, rows))} / 非表示(自身か祖先) {sum(map(hidden, rows))}"
              f" / a 札 v4 が 1 {sum(a4.get((r['cpg_path'], r['index'])) == '1' for r in rows)}"
              f" / 写しの組の遅い方の頁 {sum(r['cpg_path'] in late for r in rows)}")
        print("    年の札: " + " ".join(f"{k} {v}" for k, v in sorted(collections.Counter(year(r["cpg_path"]) for r in rows).items())))
        ls = [lab[(r["cpg_path"], r["index"])] for r in rows if (r["cpg_path"], r["index"]) in lab]
        print(f"    作者の札のある層 {len(ls)}: " + (" / ".join(f"{k} {v}" for k, v in collections.Counter(x[0] for x in ls).most_common()) or "なし"))
        cm = collections.Counter(x[1] for x in ls if x[1])
        if cm:
            print("      一言: " + " / ".join(f"「{k}」 {v}" for k, v in cm.most_common()))

    # 1. 黒消しの規則3
    print("\n== 1. 黒消しの規則3(名前 `レイヤー` 完全一致、フォルダーでない層)==")
    rey = [r for r in L if r["name"] == "レイヤー" and r["ext"] != ".clf"]
    print("  親の名前(上位 8): " + " / ".join(f"{k} {v}" for k, v in collections.Counter(map(parent_name, rey)).most_common(8)))
    show("今の規則3(親 `前面処理`)", [r for r in rey if parent_name(r) == "前面処理"])
    root = [r for r in rey if not r["parent_index"]]
    show("広げる案(頁の根の直下)", root)
    rest = [r for r in rey if r["parent_index"] and parent_name(r) != "前面処理"]
    show("どちらでもない(ほかのフォルダーの直下)", rest)
    rr = [r for r in root if r["ext"] == ".cra" and not empty(r)]
    show("広げる案のうち中身のある .cra", rr)
    # Q50 便3 の黒消しになった層は頁の根の直下ではなく、`前面処理` と同じ親の直下(兄弟)だった。その形も数える
    fp = {(r["cpg_path"], r["parent_index"]) for r in L if r["name"] == "前面処理" and r["ext"] == ".clf"}
    sib3 = [r for r in rey if (r["cpg_path"], r["parent_index"]) in fp]
    show("別の案: `前面処理` フォルダーと同じ親の直下(兄弟)", sib3)
    show("  そのうち中身のある .cra", [r for r in sib3 if r["ext"] == ".cra" and not empty(r)])
    print("    その親の名前: " + " / ".join(f"{k} {v}" for k, v in collections.Counter(map(parent_name, sib3)).most_common(6)))

    # 2. 背景
    print("\n== 2. 名前 `背景`(完全一致)==")
    bg = [r for r in L if r["name"] == "背景"]
    show("名前 `背景` の層(フォルダーを含む)", bg)
    print(f"    頁の割合: {len({r['cpg_path'] for r in bg}):,} / {len(pages):,}")
    print("    親の名前(上位 8): " + " / ".join(f"{k} {v}" for k, v in collections.Counter(map(parent_name, bg)).most_common(8)))
    sib = collections.defaultdict(list)
    for r in L:
        sib[(r["cpg_path"], r["parent_index"])].append(int(r["index"]))
    pos = collections.Counter()
    for r in bg:
        s = sib[(r["cpg_path"], r["parent_index"])]
        i = int(r["index"])
        pos["兄弟で index が最小" if i == min(s) else "兄弟で index が最大" if i == max(s) else "間"] += 1
    print("    兄弟の中の位置(index の小さい・大きいの向きが重なりの上下のどちらかは確かめていない): "
          + " / ".join(f"{k} {v}" for k, v in pos.most_common()))
    cra = [r for r in bg if r["ext"] == ".cra" and not empty(r)]
    wr = [int(r["n_white"]) / int(r["n_px"]) for r in cra if r["n_px"] not in ("", "0") and r["n_white"]]
    if wr:
        b = collections.Counter("白と数えた画素が 99% 以上" if w >= .99 else "50〜99%" if w >= .5 else "50% 未満" for w in wr)
        print(f"    中身のある .cra {len(cra)} の白の割合(n_white / n_px、器具の数): " + " / ".join(f"{k} {v}" for k, v in b.most_common()))
    oth = collections.Counter(r["name"] for r in L if r["name"] in ("用紙", "背景", "紙", "Background", "下地"))
    print("    似た名前の層: " + " ".join(f"{k} {v}" for k, v in oth.most_common()))


if __name__ == "__main__":
    main()
