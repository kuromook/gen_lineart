#!/usr/bin/env python
"""**Q50 の画の発注の一覧の点検**(Track Q の頼み `note_q_census_q50_b01_images_order_20261218.md`。.cpg を頁ごとに、
作者が全部の層に札を付ける聞き取りの画)。`cpg_order_check_20261212.py` の頁と層の対の点検は、**頁の行が頁に1行だけ**の
この形に合わないので、形の点検をここで引き直す。残りは同じ表に照らす。

点検(食い違いは止まる): 頁の行の重複 / 層の行の頁に頁の行が在り、層は自分の頁の行の後に続く / 頁の行に層が1つ以上 /
鍵の重複 / cs_v3 に在る / `file` が cs_v3 と同じ / 読めた .cra で `n_px_canvas` > 0 / 恒久除外 0 / 写しの組の遅い方の頁 0 /
非表示(自身か祖先、`visible` = 0 を祖先まで)の層の数が頼みの 6。
印字(止まらない): a 札 v4、白の画素を持つ層(cs_v3 `n_white` > 0、**画布の外も数える数**)、
その頁の層のうち一覧に入らなかった層を理由別に(規律9)。

    ./venv/bin/python tools/census/q50_order_check_20261218.py <一覧.csv> <頼みの sha256> <頼みの非表示の数>
"""
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = os.path.join(ROOT, "data", "census_full", "cs_v3")
LAY = os.path.join(C, "comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
A4 = os.path.join(C, "cpg_a_verdict_v4_20261201.csv")
COPIES = os.path.join(C, "cpg_page_file_copies_v1_20261213.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def main() -> int:
    p, sha, n_hidden = sys.argv[1], sys.argv[2], int(sys.argv[3])
    bad = collections.Counter()
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"[Q50 の画の発注の一覧: {os.path.basename(p)}] sha256 {h[:16]}…(頼みの値と{'同じ' if h == sha else '違う'})")
    bad["sha が頼みと違う"] += h != sha
    o = rd(p)
    pages = [r["cpg_path"] for r in o if r["kind"] == "page"]
    bad["頁の行の重複"] += len(pages) - len(set(pages))
    cur, per = None, collections.Counter()
    for r in o:
        if r["kind"] == "page":
            cur = r["cpg_path"]
        else:
            bad["層が自分の頁の行の後に無い"] += r["cpg_path"] != cur
            per[r["cpg_path"]] += 1
    bad["層の無い頁の行"] += sum(per[x] == 0 for x in pages)
    lay = [r for r in o if r["kind"] == "layer"]
    need = {(r["cpg_path"], r["index"]) for r in lay}
    bad["鍵の重複"] += len(lay) - len(need)
    pg = set(pages)
    allr = [r for r in rd(LAY) if r["cpg_path"] in pg]
    cs = {(r["cpg_path"], r["index"]): r for r in allr}
    a = {(r["cpg_path"], r["index"]): r["a_cpg_v4"] for r in rd(A4) if r["cpg_path"] in pg}
    cp = {r["cpg_path"]: r for r in rd(COPIES)}
    excl = exclusions.load()
    bad["cs_v3 に無い層"] += len(need - set(cs))
    bad["file が cs_v3 と違う"] += sum(r["file"] != cs[(r["cpg_path"], r["index"])]["file"] for r in lay if (r["cpg_path"], r["index"]) in cs)
    full = lambda x: x["ext"] == ".cra" and x["cra_status"] == "読めた" and int(x["n_px_canvas"] or 0) > 0
    bad["読めた .cra で描いた画素 > 0 でない"] += sum(not full(cs[k]) for k in need if k in cs)
    bad["恒久除外の頁"] += sum(x in excl for x in pg)
    late = lambda x: bool(cp.get(x, {}).get("copy_group")) and cp[x]["earliest_in_group"] != "1"
    bad["写しの組の遅い方の頁"] += sum(late(x) for x in pg)

    def hidden(k):
        while k in cs:
            if cs[k]["visible"] == "0":
                return True
            par = cs[k]["parent_index"]
            if not par:
                return False
            k = (k[0], par)
        return False

    nh = sum(hidden(k) for k in need)
    print(f"    頁 {len(pg)} / 層 {len(lay)} / 非表示(自身か祖先) {nh}(頼み {n_hidden})/ 年の札 "
          + " ".join(f"{y} {n}" for y, n in sorted(collections.Counter(cp.get(x, {}).get('year_label', '無') for x in pg).items())))
    bad["非表示の数が頼みと違う"] += nh != n_hidden
    print(f"    a 札 v4: " + " / ".join(f"a={v} {n}" for v, n in sorted(collections.Counter(a.get(k, '無し') for k in need).items()))
          + f" / 白の画素を持つ層(n_white > 0、画布の外も数える) {sum(int(cs[k]['n_white'] or 0) > 0 for k in need)}")
    out = collections.Counter()
    for k, x in cs.items():
        if k in need:
            continue
        if x["ext"] == ".clf":
            out["フォルダー(.clf)"] += 1
        elif x["ext"] != ".cra":
            out[f"{x['ext']} の層"] += 1
        elif not full(x):
            out["空(読めない、または画布の内の画素 0)"] += 1
        elif a.get(k) == "1":
            out["a 札 v4 が 1"] += 1
        else:
            out["中身のある .cra で a=0 なのに入っていない"] += 1
    print("    その頁の層で一覧に入らなかった: " + (" / ".join(f"{k} {n}" for k, n in out.most_common()) or "0"))
    bad = +bad
    for k, v in bad.items():
        print(f"    **食い違い** {k} {v}")
    print("    0 違い" if not bad else "")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
