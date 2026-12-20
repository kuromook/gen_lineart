"""PC の鉛筆のコマの表(bakugi 残りの便1、12-18)の受け入れの照合。

引数: <表.csv> <木.jsonl> <rest の画の対応表.csv> <PC の 554頁の一覧.csv>
照らすもの: sha(PC の通知の値)/ pc_id が r001〜r030 で頁が census の発注・納品と同じ /
画の大きさと縮尺が納品の対応表と同じ / poly_canvas = poly_img ÷ scale(両列とも 0.1 に丸めてあるので許しは 0.05÷scale+0.05。
最初は 0.2 で照らし、丸めの範囲の 12行が出たので丸めの上限に直した)/ 多角形の面積 = area_img /
多角形が画の中 / panel_no が 1..n_panels / 版ごとの数 / copy_class が PC の 554頁の一覧
(census が発注のときに照らした区分)と同じ / 木の頁・how が表の作者の版と同じ。
census は画を開かない。数は PC の器具が出したもので、ここでは形の整合だけを見る。
"""
import collections, csv, hashlib, json, os, sys

# 便ごと: (表の sha, 木の sha, 最初の頁の番号)。便は表のファイル名の `_bNN_` で選ぶ
BATCHES = {
    "b01": ("118b371f7a1b6ef661d57b5abaadae8485beb8d1219505c41881263646a14a97",
            "80dc86802e21a43029fb3499af6ee1a5086afd3cd3099acf3c8b77f75436005a", 1),
    "b02": ("5a7b6c63ab06fb57f82505cc1e10655091e4bce73c07d109946e32998d26a8ae",
            "f54210d80899eb76b577b554a1847f455401209c2abc4627a33446e2a26dac00", 31),
    "b03": ("021c7236abbfff962e1276cf3be06f06aab8d8714e61fdd66389fd5d14816997",
            "0c36c2a3a01764128c330734d848c78c7c6b54fd86a11218938cc7cb05a2cb6e", 61),
    "b04": ("646451d3682e64754b936f9ee9d6440c7bd89b0caa870588342a2f81fae41901",
            "4288b0902807269dc127ee9fc2f9b15e2cf880e7fa1cd25aa693b7a26c7796da", 91),
    "b05": ("75401f05eaac190679d7f2f5f91f3363f2b328b450d1e917419558c9d3fbad01",
            "7635ae67d45be0402f207aacbd614acf0068c22826abfc7bbe0b2aabeae9f81e", 121),
    "b06": ("aa913461a5e339fbbcde65bbbf743cae2389324cfa31a5d25d4c753083cb62ee",
            "f87ac052f475773bd584c738e19c038001f4b508f32fcccfda19e4dadd872316", 151),
    "b07": ("89c27b780b304102f08bd96556cbf6dcd8038c77710465fb17bc952a00dc4ae0",
            "c67471a97581fe0ac60f6ec8fe29aa41c6483fcd25643edd38e26df4aa0e1383", 181),
}
# PC が落とした頁(通知に書かれた理由)。照らす範囲から外し、外した数を印字する
DROPPED = {"b03": {"r079": "頁の画が白一色で機械が切り方を出さない(PC)"},
           "b06": {"r153": "頁の画が白一色で機械が切り方を出さない(PC)",
                   "r154": "頁の画が白一色で機械が切り方を出さない(PC)"},
           "b07": {"r189": "頁の画が白一色で機械が切り方を出さない(PC)"}}


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def shoelace(poly):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def main() -> int:
    tab, tree, chk, lst = sys.argv[1:5]
    bad = collections.Counter()
    b = next(k for k in BATCHES if f"_{k}_" in os.path.basename(tab))
    SHA_CSV, SHA_TREE, first = BATCHES[b]
    print(f"[鉛筆のコマの表 {b}]")
    for p, want in ((tab, SHA_CSV), (tree, SHA_TREE)):
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print(f"    sha256 {h[:16]}…(通知の値と{'同じ' if h == want else '違う'})")
        bad["sha が通知と違う"] += h != want
    rows = rd(tab)
    pages = {r["q"]: r for r in rd(chk) if r["kind"] == "page"}
    cls = {r.get("id") or r.get("pc_id"): r for r in rd(lst)}
    ids = sorted({r["pc_id"] for r in rows})
    drop = DROPPED.get(b, {})
    for q, why in drop.items():
        print(f"    PC が落とした頁: {q}({why})")
    want_ids = [f"r{i:03d}" for i in range(first, first + 30) if f"r{i:03d}" not in drop]
    print(f"    頁 {len(ids)}(r{first:03d}〜r{first + 29:03d} から落とした {len(drop)} を除いた {len(want_ids)} と{'同じ' if ids == want_ids else '違う'})")
    bad["頁が便の範囲でない"] += ids != want_ids
    by = collections.defaultdict(list)
    for r in rows:
        q = r["pc_id"]
        pg = pages.get(q)
        if pg is None:
            bad["納品の対応表に頁が無い"] += 1
            continue
        bad["頁のパスが納品と違う"] += r["page_path"] != pg["page_path"]
        bad["画の大きさが納品と違う"] += (r["img_w"], r["img_h"]) != (pg["out_w"], pg["out_h"])
        bad["縮尺が納品と違う"] += abs(float(r["scale"]) - float(pg["scale"])) > 1e-6
        c = cls.get(q)
        bad["copy_class が PC の一覧と違う"] += c is None or c.get("copy_class") != r["copy_class"]
        pi, pc = json.loads(r["poly_img"]), json.loads(r["poly_canvas"])
        s = float(r["scale"])
        bad["poly_canvas ≠ poly_img ÷ scale"] += len(pi) != len(pc) or any(
            abs(a / s - b) > 0.05 / s + 0.05 + 1e-6 for u, v in zip(pi, pc) for a, b in zip(u, v))
        bad["面積が area_img と違う(1% 超)"] += abs(shoelace(pi) - float(r["area_img"])) > 0.01 * float(r["area_img"]) + 1
        W, H = int(r["img_w"]), int(r["img_h"])
        bad["多角形が画の外"] += any(x < -1 or y < -1 or x > W + 1 or y > H + 1 for x, y in pi)
        by[(q, r["version"])].append(r)
    for (q, v), rs in by.items():
        n = {int(r["n_panels"]) for r in rs}
        bad["n_panels が行の数と違う"] += n != {len(rs)}
        bad["panel_no が 1..n でない"] += sorted(int(r["panel_no"]) for r in rs) != list(range(1, len(rs) + 1))
    ver = collections.Counter(r["version"] for r in rows)
    how = collections.Counter((r["version"], r["how"]) for r in rows)
    verd = collections.Counter(r["machine_panel_verdict"] for r in rows if r["version"] == "machine")
    pa = collections.Counter(v for (q, v) in by)
    print("    版: " + " / ".join(f"{k} コマ {v}・頁 {pa[k]}" for k, v in sorted(ver.items())))
    print("    how: " + " / ".join(f"{k[1]} {v}" for k, v in sorted(how.items())))
    print("    機械の版の印: " + " / ".join(f"{k} {v}" for k, v in sorted(verd.items())))
    print("    copy_class(頁): " + " / ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
        r["copy_class"] for r in {r["pc_id"]: r for r in rows}.values()).items())))
    print("    era(頁): " + " / ".join(f"{k} {v}" for k, v in sorted(collections.Counter(
        r["era"] for r in {r["pc_id"]: r for r in rows}.values()).items())))
    ah = {r["pc_id"]: r["how"] for r in rows if r["version"] == "author"}
    tl = [json.loads(x) for x in open(tree, encoding="utf-8") if x.strip()]
    print(f"    木の行 {len(tl)}")
    bad["木の頁が表と違う"] += sorted(t["pc_id"] for t in tl) != ids
    bad["木の how が表の作者の版と違う"] += sum(ah.get(t["pc_id"]) != t.get("how") for t in tl)
    bad["木の頁のパスが表と違う"] += sum(pages.get(t["pc_id"], {}).get("page_path") != t.get("page_path") for t in tl)
    bad["作者の版の無い頁"] += len(ids) - len(ah)
    tot = sum(bad.values())
    for k, v in bad.items():
        if v:
            print(f"    違い: {k} {v}")
    print(f"  食い違い {tot}")
    return 1 if tot else 0


if __name__ == "__main__":
    sys.exit(main())
