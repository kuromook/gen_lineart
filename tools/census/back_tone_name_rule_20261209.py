#!/usr/bin/env python
"""**背面処理(心理)のトーンの名前の裁定の表**(Track Q の頼み `note_q_census_back_tone_name_rule_20261209.md`)。

ユーザーの裁定(12-09、Q の AskUserQuestion の答え):
1. 層名が下の7つのどれかに**完全一致**(Python の `==`、空白も削らない)・フォルダーでない層 → 背面処理(心理)のトーン
2. **.lip** の、名前が `背面処理` に完全一致するフォルダーの**直下**の、フォルダーでない層 → 同じ。
   **但し名前が `乳首グラデ`・`キャラ線画` の層は除く**(ユーザー「この2つは外す」。扱いは別に決める)
出所(ユーザー 11-29、逐語)「背面処理（心理）トーンとしてレイヤ全体に素材として貼られているものは分類したい
（大抵は白地のベースマスクにクリッピングでのっている）」/ 12-01「qの持分と伝えて」

形は黒消しの名前の裁定の表と同じ。1 と 2 の両方に当たる層は1行にし、`rule` 列に両方を書く。
落としたもの(前方一致だけ・空白違い・フォルダー・直下のフォルダー・除いた2つの名前・.clip の同名フォルダー)は数えて印字する(規律9)。
恒久除外の頁は落とさず `excluded_page` で印を付ける。写しの組の遅い方は名前で引くので写しは作らない。

出力 `data/census_full/kk/back_tone_name_rule_layers_20261209.csv`(非公開)
**v2**(ユーザー 12-09「テキストの層は外す」、Q の頼み `note_q_census_back_tone_exclude_text_20261209.md`):
2 のフォルダーの直下から種類 `text`(`v_layer_kind`)の層も除く → `back_tone_name_rule_layers_v2_20261209.csv`。v1 は残す

    ./venv/bin/python tools/census/back_tone_name_rule_20261209.py
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "census_full", "kk", "back_tone_name_rule_layers_20261209.csv")
OUT_V2 = os.path.join(ROOT, "data", "census_full", "kk", "back_tone_name_rule_layers_v2_20261209.csv")
NAMES = ("おどろ1114", "おどろ1136", "おどろ1135", "おどろ515", "おどろ513", "マーブル DE361", "トローン1024")
FOLDER = "背面処理"
DROP_IN_FOLDER = ("乳首グラデ", "キャラ線画")
RULING = ("ユーザー 2026-12-09(Q の問いへの答え): 7つの層名の完全一致、または .lip のフォルダー「背面処理」の直下(2つの名前を除く)"
          " / 出所 11-29「背面処理（心理）トーンとしてレイヤ全体に素材として貼られているものは分類したい」")


def main() -> int:
    print("[背面処理(心理)のトーンの名前の裁定の表(Track Q の頼み 12-09)]")
    c = db.connect()
    excl = exclusions.load()
    L = c.execute("select page_path, layer_id, parent_id, name, folder from layers").fetchall()
    kind = {(p, i): k for p, i, k in c.execute("select page_path, layer_id, v_layer_kind from v_layer_kind").fetchall()}
    byid = {(p, i): (pa, nm or "", fo) for p, i, pa, nm, fo in L}
    hit = {}
    drop = collections.Counter()
    for p, i, pa, nm, fo in L:
        nm = nm or ""
        if nm in NAMES:
            if fo:
                drop["1: 完全一致のフォルダー"] += 1
            else:
                hit.setdefault((p, i), {"name": nm, "rules": []})["rules"].append("名前")
        elif nm.strip() in NAMES or nm.replace(" ", "").replace("　", "") in {n.replace(" ", "") for n in NAMES}:
            drop["1: 空白違いで一致"] += 1
        elif any(nm.startswith(n) for n in NAMES):
            drop["1: 前方一致だけ"] += 1
        par = byid.get((p, pa))
        if par and par[1] == FOLDER and par[2]:
            if not p.lower().endswith(".lip"):
                drop["2: .clip の同名フォルダーの直下(規則は .lip だけ)"] += 1
            elif fo:
                drop["2: 直下のフォルダー"] += 1
            elif nm in DROP_IN_FOLDER:
                drop[f"2: 除いた名前 {nm}"] += 1
            else:
                hit.setdefault((p, i), {"name": nm, "rules": []})["rules"].append("フォルダー")
    nf = sum(1 for p, i, pa, nm, fo in L if nm == FOLDER and fo)
    nf_lip = sum(1 for p, i, pa, nm, fo in L if nm == FOLDER and fo and p.lower().endswith(".lip"))
    nf_pages = len({p for p, i, pa, nm, fo in L if nm == FOLDER and fo and p.lower().endswith(".lip")})
    print(f"    フォルダー「{FOLDER}」: 全 {nf:,} / .lip {nf_lip:,}(頁 {nf_pages:,})")
    out = []
    for (p, i), h in sorted(hit.items()):
        rule = "+".join(h["rules"])
        out.append(dict(page_path=p, layer_id=i,
                        matched_name=h["name"] if "名前" in h["rules"] else f"folder:{FOLDER}",
                        rule=rule, file_format=os.path.splitext(p)[1].lower(), v_layer_kind=kind.get((p, i), ""),
                        excluded_page=int(p in excl), label="背面処理のトーン",
                        label_source="ユーザーの裁定(名前)", ruling=RULING))
    rc = collections.Counter(r["rule"] for r in out)
    print(f"    層 {len(out):,} / 頁 {len({r['page_path'] for r in out}):,}  規則: "
          + " / ".join(f"{a} {b:,}" for a, b in rc.most_common()))
    for fmt in (".clip", ".lip"):
        s = [r for r in out if r["file_format"] == fmt]
        print(f"        {fmt}: 層 {len(s):,} / 頁 {len({r['page_path'] for r in s}):,}")
    nn = collections.Counter(r["matched_name"] for r in out if "名前" in r["rule"])
    print("        名前ごと(1 に当たる層): " + " / ".join(f"{n} {nn[n]:,}" for n in NAMES))
    print("        フォルダーの直下(2 に当たる層)の v_layer_kind: " + " / ".join(
        f"{a} {b:,}" for a, b in collections.Counter(r["v_layer_kind"] for r in out if "フォルダー" in r["rule"]).most_common(6)))
    print(f"        恒久除外の頁の層(落とさず印) {sum(r['excluded_page'] for r in out):,}")
    cats = ["1: 完全一致のフォルダー", "1: 空白違いで一致", "1: 前方一致だけ", "2: .clip の同名フォルダーの直下(規則は .lip だけ)",
            "2: 直下のフォルダー"] + [f"2: 除いた名前 {n}" for n in DROP_IN_FOLDER]
    print("    落とした: " + " / ".join(f"{a} {drop[a]:,}" for a in cats))
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out):,} 行、非公開)")
    # v2(ユーザー 12-09「テキストの層は外す」): フォルダーの直下の層から種類 text も除く。v1 は残す(規律10)
    out2, drop2 = [], collections.Counter()
    for r in out:
        if "フォルダー" in r["rule"] and r["v_layer_kind"] == "text":
            if r["rule"] == "フォルダー":
                drop2["2: 種類 text(行を落とした)"] += 1
                continue
            drop2["2: 種類 text(名前にも当たるので名前だけで残した)"] += 1
            r = {**r, "rule": "名前"}
        out2.append(r)
    print(f"    v2: 層 {len(out2):,} / 頁 {len({r['page_path'] for r in out2}):,}  規則: "
          + " / ".join(f"{a} {b:,}" for a, b in collections.Counter(r["rule"] for r in out2).most_common())
          + "  / 落とした: " + (" / ".join(f"{a} {b}" for a, b in drop2.items()) or "0"))
    with open(OUT_V2, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out2[0])); w.writeheader(); w.writerows(out2)
    print(f"    → {OUT_V2}({len(out2):,} 行、非公開。v1 は残した)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
