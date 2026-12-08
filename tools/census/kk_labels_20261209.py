#!/usr/bin/env python
"""**黒消しの札の3つの表**(Track Q の頼み `note_q_census_kuro_keshi_labels_q36_q38_names_copies_20261209.md`)。
ユーザー 12-09(Q へ、逐語)「1　乗せてもらう　2　写す」。

**作者・ユーザーの答えで、推測の列ではない。** 新しい走行はしない。

(1) **名前の裁定の表** `kk_name_rule_layers_20261209.csv` —— ユーザーの裁定 2026-12-08(逐語「縦ではじまる・横で始まるだと
    関係ないものを巻き込む可能性がたかい　縦・横・横短・縦短・二本消し・三本消し・keshi　は確定で黒消しで良いが完全マッチで」)。
    構造 DB の全層から、層名が7つのどれかに**完全一致**(Python の `==`、空白も削らない)する**フォルダーでない**層。
    `label_source` = `ユーザーの裁定(名前)`。作者が1層ずつ見た札ではないので、作者の札の表とは別の表。
    落としたもの(フォルダー・空白を削れば一致する層・前方一致だけの層)は数えて印字する(規律9)。
    恒久除外の頁は落とさず `excluded_page` の列で印を付ける(名簿の範囲は母集団・候補の便)
    **v2**(12-09、Track Q の頼み・ユーザー「ok」)`kk_name_rule_layers_v2_20261209.csv`: v1 の列に `author_override`・
    `author_override_src`・`label_effective` を足す。名前の裁定の層に作者が1層ずつ答えた札(写しからの札は除く)があり、
    黒消しと食い違うときは作者の札が勝つ(規律6)。v1 は消さない(規律10)
(2) **Q36〜Q38 の作者の札の表** `kk_author_labels_q36_q38_20261209.csv` —— Q の表(sha256 先頭 617b9b82f69d7937、50行)を
    点検して置く。列は Q35 の表と同じ。点検: 鍵の重複 / 各登録の画の一覧に在る(q37 は Q37 と Q37x の一覧の和)/
    Q35 の表・名前 effect の表と重ならない。(1) の名前の表と重なる行は数と作者の札を印字する(別の軸なので食い違いではない)
(3) **写しの表** `kk_author_labels_copies_20261209.csv` —— Q35〜Q38 の作者の札の頁のうち、`page_file_copies_20261123.csv` で
    組を持つ頁(バイトまで同じ写し)。札の頁が組の最も早い頁(`earliest_in_group`=1)なら、組の**早くない**頁の同じ `layer_id` へ
    写す(構造 DB で層名が同じことを確かめる)。`copied_from_page` = 元の頁、`label_source` = `写しから(作者は見ていない)`、
    他の列は元のまま。写さなかったものは理由別に数える。**バイトが違って中身が同じ組には写さない**(列も裁定も無い)

**但し書き**: (2)(3) は群に寄せて引いた行。黒消しの数を名前の外の黒消しの割合として引用しない。名前 effect の表とは足さない。
Q の見た後の規則 R2 は列にしない(条例2)。

    ./venv/bin/python tools/census/kk_labels_20261209.py
"""
import collections
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "kk")
Q_IN = os.path.join(D, "kk_author_labels_q36_q38_20261209.csv")
Q_SHA = "617b9b82f69d7937"
Q35 = os.path.join(ROOT, "data", "census_full", "q35", "q35_author_labels_20261207.csv")
EFFECT = os.path.join(ROOT, "data", "census_full", "q31", "q_effect_author_labels_20261128.csv")
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")
ORDERS = {"q36": ["q36_draw30_images_order_20261207.csv"],
          "q37": ["q37_draw30_images_order_20261208.csv", "q37x_draw24_images_order_20261208.csv"],
          "q38": ["q38_ruling5_images_order_20261208.csv"]}
NAMES = ("縦", "横", "横短", "縦短", "二本消し", "三本消し", "keshi")
RULING = "ユーザー 2026-12-08「縦・横・横短・縦短・二本消し・三本消し・keshi　は確定で黒消しで良いが完全マッチで」"
OUT_NAME = os.path.join(D, "kk_name_rule_layers_20261209.csv")
OUT_COPY = os.path.join(D, "kk_author_labels_copies_20261209.csv")
OUT_NAME_V2 = os.path.join(D, "kk_name_rule_layers_v2_20261209.csv")


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def wr(p, rows, cols):
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)


def main() -> int:
    print("[黒消しの札の3つの表(Track Q の頼み 12-09)]")
    key = lambda r: (r["page_path"], int(r["layer_id"]))
    bad = collections.Counter()
    c = db.connect()
    excl = exclusions.load()

    # (1) 名前の裁定
    rows = c.execute("select page_path, layer_id, name, folder from layers").fetchall()
    hit, fold, strip_only, prefix_only = [], 0, collections.Counter(), collections.Counter()
    for p, i, nm, fo in rows:
        nm = nm or ""
        if nm in NAMES:
            if fo:
                fold += 1
            else:
                hit.append((p, i, nm))
        elif nm.strip() in NAMES:
            strip_only[nm.strip()] += 1
        elif any(nm.startswith(n) for n in NAMES):
            prefix_only[next(n for n in NAMES if nm.startswith(n))] += 1
    kind = dict(((p, i), k) for p, i, k in c.execute("select page_path, layer_id, v_layer_kind from v_layer_kind").fetchall())
    out1 = [dict(page_path=p, layer_id=i, matched_name=nm, file_format=os.path.splitext(p)[1].lower(),
                 v_layer_kind=kind.get((p, i), ""), excluded_page=int(p in excl), label="黒消し",
                 label_source="ユーザーの裁定(名前)", ruling=RULING) for p, i, nm in sorted(hit)]
    print(f"    (1) 名前の完全一致・フォルダーでない層 {len(out1):,} / 頁 {len({r['page_path'] for r in out1}):,}")
    for fmt in (".clip", ".lip"):
        s = [r for r in out1 if r["file_format"] == fmt]
        print(f"        {fmt}: 層 {len(s):,} / 頁 {len({r['page_path'] for r in s}):,}")
    print("        名前ごと: " + " / ".join(f"{n} {sum(r['matched_name'] == n for r in out1):,}" for n in NAMES))
    print(f"        恒久除外の頁の層(落とさず印) {sum(r['excluded_page'] for r in out1):,}")
    print(f"        落とした: 完全一致のフォルダー {fold:,} / 空白を削れば一致 {sum(strip_only.values()):,}"
          f"({dict(strip_only)})/ 前方一致だけ {sum(prefix_only.values()):,}({dict(prefix_only)})")
    wr(OUT_NAME, out1, list(out1[0]))

    # (2) Q36〜Q38 の作者の札
    s = hashlib.sha256(open(Q_IN, "rb").read()).hexdigest()
    print(f"    (2) {os.path.basename(Q_IN)} sha256 {s[:16]}(Q の値と一致: {s.startswith(Q_SHA)})")
    if not s.startswith(Q_SHA):
        return 1
    q = rd(Q_IN)
    q35 = rd(Q35)
    if [*q[0]] != [*q35[0]]:
        bad["列が Q35 の表と違う"] += 1
    if len({key(r) for r in q}) != len(q):
        bad["鍵の重複"] += 1
    eff = {key(r) for r in rd(EFFECT)}
    k35 = {key(r) for r in q35}
    for reg, fs in ORDERS.items():
        ok = {key(r) for f in fs for r in rd(os.path.join(ROOT, "outbox", f)) if r["kind"] == "layer"}
        sub = [r for r in q if r["registration"] == reg]
        miss = sum(key(r) not in ok for r in sub)
        print(f"        {reg}: {len(sub)} 行 / 画の一覧の層 {len(ok)} / 一覧に無い {miss} / 札 "
              + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in sub).most_common()))
        bad["画の一覧に無い"] += miss
    bad["Q35 の表と重なる"] += sum(key(r) in k35 for r in q)
    bad["名前 effect の表と重なる"] += sum(key(r) in eff for r in q)
    bad["登録が q36〜q38 でない"] += sum(r["registration"] not in ORDERS for r in q)
    bad["label_source が作者でない"] += sum(r["label_source"] != "作者" for r in q)
    bad["copied_from_page が空でない"] += sum(bool(r["copied_from_page"]) for r in q)
    nm_hit = {(p, i) for p, i, _ in hit}
    ov = [r for r in q35 + q if key(r) in nm_hit]
    print(f"        (1) の名前の表と重なる作者の札の行 {len(ov)}(「名前の外」は effect・成人修正・モザイクの外で、7つの名前とは別の軸)"
          f": 作者の札 " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in ov).most_common())
          + " / 登録 " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["registration"] for r in ov).most_common()))

    # (3) 写し
    cp = rd(COPIES)
    grp = {r["page_path"]: r for r in cp}
    members = collections.defaultdict(list)
    for r in cp:
        if r["copy_group"]:
            members[r["copy_group"]].append(r)
    name = {}
    lab = q35 + q
    pages = {r["page_path"] for r in lab}
    for p, i, nm in c.execute(
            "select page_path, layer_id, name from layers where page_path in (select unnest(?))", [sorted(
                {m["page_path"] for r in lab if grp.get(r["page_path"], {}).get("copy_group")
                 for m in members[grp[r["page_path"]]["copy_group"]]})]).fetchall():
        name[(p, i)] = nm
    why = collections.Counter()
    out3 = []
    for r in lab:
        g = grp.get(r["page_path"], {}).get("copy_group")
        if not g:
            why["組を持たない頁の層"] += 1
            continue
        if grp[r["page_path"]]["earliest_in_group"] != "1":
            why["札の頁が組の最も早い頁でない(写さず)"] += 1
            continue
        for m in members[g]:
            if m["page_path"] == r["page_path"]:
                continue
            if m["earliest_in_group"] == "1":
                why["写し先も最も早い頁(同じ札の別の写し)"] += 1
                continue
            k0, k1 = (r["page_path"], int(r["layer_id"])), (m["page_path"], int(r["layer_id"]))
            if k1 not in name:
                why["写し先に同じ layer_id が無い"] += 1; continue
            if name[k1] != name.get(k0):
                why["写し先の層名が違う"] += 1; continue
            out3.append({**r, "page_path": m["page_path"], "copied_from_page": r["page_path"],
                         "label_source": "写しから(作者は見ていない)"})
    print(f"    (3) 札の層 {len(lab)}(Q35 {len(q35)} + Q36〜Q38 {len(q)})/ 札の頁 {len(pages)} / "
          f"組を持つ札の頁 {sum(1 for p in pages if grp.get(p, {}).get('copy_group'))}")
    print(f"        写した行 {len(out3)} / 写し先の頁 {len({r['page_path'] for r in out3})} / "
          f"元の頁 {len({r['copied_from_page'] for r in out3})} / 元の層 {len({(r['copied_from_page'], r['layer_id']) for r in out3})}")
    print("        写さなかった: " + " / ".join(f"{a} {b}" for a, b in why.most_common()))
    print("        写した札: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(r["author_label"] for r in out3).most_common()))
    if any(r["page_path"] in pages for r in out3):
        bad["写し先に作者の札が既に在る頁"] += 1
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    if out3:
        wr(OUT_COPY, out3, list(q[0]))
    # (1) v2: 作者の札が名前の裁定と食い違う層に例外の印(Track Q の頼み、ユーザー 12-09「ok」)。v1 は残す(規律10)
    auth = {}
    for r in rd(EFFECT) + q35 + q:
        if r["label_source"] == "作者":
            auth.setdefault(key(r), []).append(r)
    ov_n = collections.Counter()
    out1b = []
    for r in out1:
        a = auth.get((r["page_path"], r["layer_id"]), [])
        d = [x for x in a if x["author_label"] != "黒消し"]
        ov_n["作者の札なし" if not a else "作者の札が黒消し" if not d else "作者の札が違う → 例外"] += 1
        out1b.append({**r, "author_override": d[0]["author_label"] if d else "",
                      "author_override_src": f"作者の札 {d[0]['item_id']}(一言「{d[0]['comment']}」)" if d else "",
                      "label_effective": d[0]["author_label"] if d else r["label"]})
        if len(d) > 1:
            bad["1層に食い違う作者の札が複数"] += 1
    print("    (1) v2 例外の印(作者の札が勝つ。写しからの札は作者が見ていないので使わない): "
          + " / ".join(f"{a} {b:,}" for a, b in ov_n.most_common()))
    for r in out1b:
        if r["author_override"]:
            print(f"        例外: 層 {r['layer_id']}・{r['author_override_src']}")
    if +bad:
        return 1
    wr(OUT_NAME_V2, out1b, list(out1b[0]))
    print(f"    → {OUT_NAME} / {OUT_NAME_V2} / {Q_IN}(置いたまま)/ {OUT_COPY}。0 違い")
    print("    但し書き: (2)(3) は群に寄せて引いた札。黒消しの数を名前の外の割合として引用しない。名前 effect の札の表とは足さない")
    return 0


if __name__ == "__main__":
    sys.exit(main())
