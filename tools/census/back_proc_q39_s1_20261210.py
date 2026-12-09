#!/usr/bin/env python
"""**背面処理: Q39 の作者の札の表と、推測の列 S1**(Track Q の頼み `note_q_census_back_tone_q39_labels_s1_guess_20261210.md`)。
ユーザー 12-10(Q の問いへの答え)「同じ区分「背面処理」にまとめる」/「推測の列として載せる」。

(1) **Q39 の作者の札** `q39_author_labels_20261210.csv`(Q の表、30行、sha256 先頭 868cc6cf7da022a8)を点検して置く。
    点検: 鍵の重複 / Q39 の画の一覧に在る / 他の作者の札の表(名前 effect・Q35・Q36〜Q38)と重ならない /
    背面処理の名前の裁定 v2 と重ならない(名前の外)
(2) **推測の列 `back_proc_s1_guess`**(推測。作者の札ではない)。census の列だけで定義から引き直す:
    .clip・`v_layer_kind` raster・フォルダーでない・`clip_raw` ≠ 0・**下地**(同じ親の中で `order_in_parent` の小さい側に
    下りて最も近い `clip_raw` = 0 の兄弟)の n_white / n_drawn ≥ .9・層の n_pure_black / n_drawn ≥ .9・層の n_drawn / canvas_px ≥ .02。
    白さの列は `white_column/white_column_layers_b*_20261122.csv`。落ちたものは理由別に数える(規律9)。
    **census の表は母集団を落とさず全部載せ、印の列を付ける**(恒久除外の頁・写しの遅い方・名前の裁定 v2・作者の札の在る層)。
    Q の母集団(それらを落とし、Q39 の作者の札の層は残す)に絞った数を Q の一覧(205層、sha256 先頭 6d3522f1752e0633)と照らす

**v2**(Track Q の頼み 12-10): `label_effective`・`label_effective_src` を足す。作者の札(Q39・名前 effect・Q35〜Q38)が在れば
    その区分(`author_class_v2`)が勝つ、無ければ 背面処理(推測)。v1 は残す(規律10)。下地がフォルダーの層は定義の外のまま

**但し書き**: 作者の20行で 16/20 = 80%(棒ちょうど)、背面処理のベタを含めると 20/20(区分の決定の後の読み)/
新(2020〜)は4行しか確かめていない(3/4)/ 登録の前に名前の裁定の層を見て引いた線 / .lip は画素が無いので対象外 /
覗きの群 10行に背面処理 0。名前の裁定の表とは別の列で、足さない。

    ./venv/bin/python tools/census/back_proc_q39_s1_20261210.py
"""
import collections
import csv
import glob
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "kk")
LAB = os.path.join(D, "q39_author_labels_20261210.csv")
LAB_SHA = "868cc6cf7da022a8"
QS1 = os.path.join(D, "q39_s1_guess_layers_20261210.csv")
QS1_SHA = "6d3522f1752e0633"
ORDER = os.path.join(ROOT, "outbox", "q39_draw30_images_order_20261209.csv")
WHITE = sorted(glob.glob(os.path.join(ROOT, "data", "census_full", "white_column", "white_column_layers_b*_20261122.csv")))
NAME_V2 = os.path.join(D, "back_tone_name_rule_layers_v2_20261209.csv")
COPIES = os.path.join(ROOT, "data", "census_full", "page_file_copies_20261123.csv")
OTHER_LABELS = [os.path.join(ROOT, "data", "census_full", "q31", "q_effect_author_labels_20261128.csv"),
                os.path.join(ROOT, "data", "census_full", "q35", "q35_author_labels_20261207.csv"),
                os.path.join(D, "kk_author_labels_q36_q38_20261209.csv")]
OUT = os.path.join(D, "back_proc_s1_guess_layers_20261210.csv")
OUT_V2 = os.path.join(D, "back_proc_s1_guess_layers_v2_20261210.csv")
T_BASE_WHITE, T_BLACK, T_FRAC = 0.9, 0.9, 0.02


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def sha_ok(p, want):
    s = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f"    {os.path.basename(p)} sha256 {s[:16]}(Q の値と一致: {s.startswith(want)})")
    return s.startswith(want)


def main() -> int:
    print("[背面処理: Q39 の作者の札と推測の列 S1(Track Q の頼み 12-10)]")
    key = lambda r: (r["page_path"], int(r["layer_id"]))
    bad = collections.Counter()
    if not (sha_ok(LAB, LAB_SHA) and sha_ok(QS1, QS1_SHA)):
        return 1

    # (1)
    lab = rd(LAB)
    if [*lab[0]] != [*rd(OTHER_LABELS[2])[0]]:
        bad["(1) 列が黒消しの作者の札の表と違う"] += 1
    if len({key(r) for r in lab}) != len(lab):
        bad["(1) 鍵の重複"] += 1
    order = {key(r) for r in rd(ORDER) if r["kind"] == "layer"}
    bad["(1) Q39 の一覧に無い"] += sum(key(r) not in order for r in lab)
    other = {key(r): r for f in OTHER_LABELS for r in rd(f)}
    bad["(1) 他の作者の札の表と重なる"] += sum(key(r) in other for r in lab)
    v2 = {key(r) for r in rd(NAME_V2)}
    bad["(1) 名前の裁定 v2 と重なる"] += sum(key(r) in v2 for r in lab)
    print(f"    (1) {len(lab)} 行 / 一覧の層 {len(order)}。札: "
          + " / ".join(f"{a}→{b} {n}" for (a, b), n in collections.Counter(
              (r["author_label"], r["author_class_v2"]) for r in lab).most_common()))

    # (2)
    c = db.connect()
    W = {}
    for f in WHITE:
        for r in rd(f):
            W[(r["page_path"], int(r["layer_id"]))] = r
    print(f"    白さの列 {len(WHITE)} 本 / {len(W):,} 層")
    rows = c.execute("select l.page_path, l.layer_id, l.parent_id, l.order_in_parent, l.clip_raw, l.folder, v.v_layer_kind "
                     "from layers l join v_layer_kind v using (page_path, layer_id) where l.page_path like '%.clip'").fetchall()
    kids = collections.defaultdict(list)
    for r in rows:
        kids[(r[0], r[2])].append(r)
    for v in kids.values():
        v.sort(key=lambda r: (r[3] is None, r[3] or 0))
    drop = collections.Counter()
    hits = []

    def num(x):
        return float(x) if x not in ("", None) else None

    for v in kids.values():
        for j, r in enumerate(v):
            p, i, pa, o, clip, fo, kind = r
            if fo or kind != "raster" or not clip:
                continue
            base = next((b for b in reversed(v[:j]) if not b[4]), None)
            if base is None:
                drop["下地が無い(下の兄弟が全部クリッピング)"] += 1; continue
            if base[5]:
                drop["下地がフォルダー"] += 1; continue
            w, wb = W.get((p, i)), W.get((base[0], base[1]))
            if w is None or wb is None:
                drop["白さの列に無い(層か下地)"] += 1; continue
            nd, nb, cp = num(w["n_drawn"]), num(w["n_pure_black"]), num(w["canvas_px"])
            bd, bw = num(wb["n_drawn"]), num(wb["n_white"])
            if not nd or nb is None or not cp:
                drop["層が描けていない・描いた画素 0"] += 1; continue
            if not bd or bw is None:
                drop["下地が描けていない・描いた画素 0"] += 1; continue
            fb, fbk, ff = bw / bd, nb / nd, nd / cp
            if fb < T_BASE_WHITE:
                drop["下地の白 < .9"] += 1; continue
            if fbk < T_BLACK:
                drop["層の純黒 < .9"] += 1; continue
            if ff < T_FRAC:
                drop["頁に占める割合 < .02"] += 1; continue
            hits.append(dict(page_path=p, layer_id=i, base_layer_id=base[1], base_white=round(fb, 4),
                             pure_black=round(fbk, 4), page_frac=round(ff, 4)))
    n_clip = sum(1 for r in rows if not r[5] and r[6] == "raster" and r[4])
    print(f"    (2) .clip の raster・クリッピングの層 {n_clip:,} → S1 に当たる {len(hits):,}")
    print("        落とした: " + " / ".join(f"{a} {b:,}" for a, b in drop.most_common()))

    excl = exclusions.load()
    cp = {r["page_path"]: r for r in rd(COPIES)}
    lab_k = {key(r) for r in lab}
    for h in hits:
        k = (h["page_path"], h["layer_id"])
        g = cp.get(h["page_path"], {})
        h.update(back_proc_s1_guess=1, excluded_page=int(h["page_path"] in excl),
                 late_copy=int(bool(g.get("copy_group")) and g.get("earliest_in_group") != "1"),
                 in_name_rule_v2=int(k in v2),
                 author_label_src=("q39" if k in lab_k else other[k]["registration"] if k in other else ""),
                 label_source="推測(S1、Q39 の登録の規則)")
    for col in ("excluded_page", "late_copy", "in_name_rule_v2"):
        print(f"        {col} = 1: {sum(h[col] for h in hits):,}")
    print("        作者の札の在る層: " + " / ".join(f"{a} {b}" for a, b in collections.Counter(
        h["author_label_src"] for h in hits if h["author_label_src"]).most_common()))
    qpop = [h for h in hits if not (h["excluded_page"] or h["late_copy"] or h["in_name_rule_v2"]
                                    or h["author_label_src"] not in ("", "q39"))]
    qs = {key(r) for r in rd(QS1)}
    mine = {(h["page_path"], h["layer_id"]) for h in qpop}
    print(f"        Q の母集団に絞る(恒久除外・写しの遅い方・名前の裁定 v2・Q39 以外の作者の札を落とす): {len(qpop):,}"
          f" / Q の一覧 {len(qs)} / 共通 {len(mine & qs)} / census だけ {len(mine - qs)} / Q だけ {len(qs - mine)}")
    if mine != qs:
        bad["(2) Q の一覧と集合が違う"] += 1
        for k in sorted(mine ^ qs)[:5]:
            print(f"        例 {k}")
    inq = [h for h in hits if h["author_label_src"] == "q39"]
    print(f"        Q39 の作者の札の層のうち S1 に当たる {len(inq)}: " + " / ".join(
        f"{a} {b}" for a, b in collections.Counter(next(r["author_class_v2"] for r in lab if key(r) == (h["page_path"], h["layer_id"]))
                                                   for h in inq).most_common()))
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    hits.sort(key=lambda h: (h["page_path"], h["layer_id"]))
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hits[0])); w.writeheader(); w.writerows(hits)
    # v2(Track Q の頼み 12-10、規則はユーザー 12-09「ok」の 作者の札 > 裁定・推測): 作者の札が在れば label_effective はその区分
    labs = {key(r): r for r in lab}
    labs.update(other)
    hv2, eff = [], collections.Counter()
    for h in hits:
        a = labs.get((h["page_path"], h["layer_id"]))
        e = (a["author_class_v2"] or a["author_label"]) if a else "背面処理(推測)"
        src = f"作者の札 {a['item_id']}" if a else "推測 S1"
        hv2.append({**h, "label_effective": e, "label_effective_src": src})
        eff[(e, "作者" if a else "推測")] += 1
    print("    v2 label_effective: " + " / ".join(f"{a}({b}) {n:,}" for (a, b), n in eff.most_common()))
    with open(OUT_V2, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hv2[0])); w.writeheader(); w.writerows(hv2)
    print(f"    → {OUT}({len(hits):,} 行、非公開)/ {OUT_V2}(v2、v1 は残す)/ {LAB}(置いたまま)。0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
