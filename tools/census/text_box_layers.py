#!/usr/bin/env python
"""**字の箱の層の列(PC14 の規則)**—— Track PC の頼み `note_pc_census_text_box_layers_rule_and_order5_20261207.md`。
ユーザー 12-07「進めて」(PC の「規則と区画の当て方を census に渡し列を作ってもらう」に)。

**規則(決定論。名前と置き場)**: フォルダーでない層(`v_layer_kind` が folder・frame_folder でない)で、名前が `^コマ\\s*\\d+$`、
直の親フォルダーの名前がちょうど `text` → `text_box_rule = 1`(モノローグ・ナレーション・フキダシの層)。

**的中を示した範囲は 2023b 以降の標本だけ**: 規則を作った後に見せた 20層で作者 20/20(PC14)。規則を作るときに見た 8層(PC13)は
証拠に数えない。2023b より前の当たりは作者が見ていない。取りこぼし(規則に当たらない字の箱の層)は測っていない(規律13)。

点検: 当たる層の数(PC の申告 83、年代札の内訳)/ PC14 の 20層・PC13 の 8層が当たる / 便5 の一覧 7層が当たり 2023b 以降で、
便4 の層の一覧・PC13・PC14 に無い(画が手元に無い)/ 便5 の中の同じバイトの頁(写しの組。版の同定は作者に聞くまで決めない)。

**作者の裁定の列 `author_ruling`**(12-07 に足した。規則の列 `text_box_rule` は書き換えない —— 規律10): PC14 の 20層・PC13 の 8層は
字の箱の層。規則に当たる 1層(2024b の「コマ 1」、PC の受け渡し `note_pc_census_text_box_table_v1_20261207.md`)は作者 12-07「a」=
**コマの枠**(規則の外れ)。ほかの層は作者が見ていない(空)。

出力 `data/census_full/panel_cut/pc14_text_box/text_box_layers_20261207.csv`(非公開。当たる層だけ、年代札・作者の答えの出所つき)。
"""
import collections
import csv
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc14_text_box")
ANS = os.path.join(D, "pc14_author_answers_20261207.csv")
ORD5 = os.path.join(D, "pc_order5_text_box_layers_20261207.csv")
PC13 = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc13_author_ruling", "pc13_koma2_author_ruling_20261206.csv")
ORD4 = os.path.join(ROOT, "outbox", "pc_order4_frame_layers_images_order_20261206.csv")
OUT = os.path.join(D, "text_box_layers_20261207.csv")
MISS = (("F:\\manuscripts\\2024b\\fitness\\kurip - nomerge\\page0040.clip", 34), "panel_frame", "作者 2026-12-07「a」(PC の受け渡し)")
SHA = {ANS: "c36d0f2f24261bee", ORD5: "70d989e457b7b15b"}
NAME = re.compile(r"^コマ\s*\d+$")
POST = ("2023b", "2024", "2024b", "2024c", "2025")


def era(p):
    return p.replace("/", "\\").split("\\")[2]


def main() -> int:
    print("[字の箱の層の列(PC14 の規則、Track PC の頼み)]")
    for p, h in SHA.items():
        s = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print(f"    {os.path.basename(p)} sha256 {s[:16]}(PC の値と一致: {s.startswith(h)})")
        if not s.startswith(h):
            return 1
    con = db.connect()
    rows = con.execute("""
        select l.page_path, l.layer_id, l.name, k.v_layer_kind, p.name
        from layers l join v_layer_kind k using (page_path, layer_id)
        left join layers p on p.page_path = l.page_path and p.layer_id = l.parent_id
        where k.v_layer_kind not in ('folder', 'frame_folder')""").fetchall()
    drop = collections.Counter()
    hit = []
    for pp, i, n, kind, parent in rows:
        if not (n and NAME.match(n)):
            continue
        if parent != "text":
            drop["名前は当たるが直の親が text でない"] += 1
            continue
        hit.append((pp, i, n, kind))
    print(f"    フォルダーでない層 {len(rows):,} → 名前が当たる {len(hit) + sum(drop.values()):,} → 規則に当たる **{len(hit)}**(PC の申告 83)")
    for k, v in drop.items():
        print(f"      落とした {v:,}  {k}")
    print("    年代札: " + " / ".join(f"{a} {b}" for a, b in sorted(collections.Counter(era(r[0]) for r in hit).items())))
    print("    層の種類: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r[3] for r in hit).most_common()))
    hk = {(r[0], r[1]) for r in hit}
    bad = collections.Counter()
    ans = list(csv.DictReader(open(ANS, encoding="utf-8")))
    a_k = {(r["page_path"], int(r["layer_id"])): r for r in ans}
    print(f"    PC14 の作者の答え {len(ans)} 層: 規則に当たる {sum(k in hk for k in a_k)} / 札 " +
          " / ".join(f"{a} {b}" for a, b in collections.Counter(r["layer_answer"] for r in ans).most_common()) +
          " / 区画 " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["boxes_answer"] for r in ans).most_common()))
    if sum(k in hk for k in a_k) != len(ans):
        bad["PC14 の層が規則に当たらない"] += 1
    p13 = list(csv.DictReader(open(PC13, encoding="utf-8")))
    p13k = {(r["page_path"], int(r["layer_id"])) for r in p13}
    print(f"    PC13 の 8層(規則を作るときに見た。証拠に数えない): 規則に当たる {len(p13k & hk)} / {len(p13k)}")
    o5 = list(csv.DictReader(open(ORD5, encoding="utf-8")))
    o5k = [(r["page_path"], int(r["layer_id"])) for r in o5]
    o4 = {(r["page_path"], int(r["layer_id"])) for r in csv.DictReader(open(ORD4, encoding="utf-8")) if r["kind"] == "layer"}
    post = {k for k in hk if era(k[0]) in POST}
    print(f"    2023b 以降の当たり {len(post)}(PC の申告 79)/ 便4 か PC13・PC14 に在る {len(post & (o4 | p13k | set(a_k)))} / 無い {len(post - o4 - p13k - set(a_k))}")
    print(f"    便5 の一覧 {len(o5)} 層: 規則に当たる {sum(k in hk for k in o5k)} / 2023b 以降 {sum(k in post for k in o5k)} / "
          f"便4・PC13・PC14 に在る {sum(k in (o4 | p13k | set(a_k)) for k in o5k)} / 鍵の重複 {len(o5k) - len(set(o5k))}")
    if set(o5k) != post - o4 - p13k - set(a_k):
        bad["便5 の一覧 ≠ 2023b 以降の当たりのうち画の無い層"] += 1
    fh = dict(con.execute("select page_path, f_sha256 from file_hashes").fetchall())
    g = collections.defaultdict(list)
    for r in o5:
        g[fh.get(r["page_path"])].append(r["req_id"])
    same = [v for v in g.values() if len(v) > 1]
    print(f"    便5 の中でファイルのバイトが同じ頁の組 {len(same)}: {same}(版の同定は作者に聞くまで決めない)")
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k}")
        return 1
    assert MISS[0] in hk, "規則の外れの層が規則に当たらない"
    print(f"    作者の裁定: 字の箱 {len(set(a_k) | p13k)} 層 / コマの枠(規則の外れ)1 層 = 層 {MISS[0][1]}(2024b の「コマ 1」)/ 作者が見ていない {len(hk) - len(set(a_k) | p13k) - 1}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_path", "layer_id", "v_layer_kind", "era_tag", "text_box_rule", "author_seen", "author_ruling", "author_ruling_src", "rule_version"])
        for pp, i, n, kind in sorted(hit):
            seen = "pc14_20261207" if (pp, i) in a_k else "pc13_20261206(規則を作るときに見た)" if (pp, i) in p13k else ""
            if (pp, i) == MISS[0]:
                ar, src = MISS[1], MISS[2]
            elif (pp, i) in a_k:
                ar, src = "text_box", "作者 PC14 2026-12-07"
            elif (pp, i) in p13k:
                ar, src = "text_box", "作者 PC13 2026-12-06"
            else:
                ar, src = "", ""
            w.writerow([pp, i, kind, era(pp), 1, seen, ar, src, "pc14_v1"])
    print(f"    → {OUT}({len(hit)} 行、非公開)。0 違い")
    print("    但し書き: 的中は 2023b 以降の 20層の標本(20/20)だけ。2023b より前の当たりと取りこぼしは測っていない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
