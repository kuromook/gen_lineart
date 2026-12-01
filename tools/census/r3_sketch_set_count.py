#!/usr/bin/env python
"""**R3: 対 v6 の 1,726頁で `sketch set` フォルダーとその下の層・「資料」の祖先を数える**(Track R の問い合わせ
`note_census_r3_sketch_set_folder_count_20261201.md`。登録 `config/prereg_r3_page_sketch_line_sets_20261130.md` `8f4ea2f`)。

**数えるだけ。規則にしない**(規律13。的中と取りこぼしは R が段2 の作者の答えで示す)。新しい画素の列は作らない。

- 母集団: 対 v6 の manifest の頁(1,726。`r3_stage1_pages.py` と同じ読み方)。恒久除外の頁は外して数を印字
- `sketch set` = フォルダーで、名前を NFKC・casefold・前後の空白を落として **ちょうど `sketch set`**。
  **揺れた綴り** = 空白・`_`・`-`・`・` を落とすと `sketchset` になるが上に当たらないフォルダー名。**綴りごとに別に数える**(本数には入れない)
- 「下の層」= 祖先(どの深さでも)に `sketch set` を持つ層。候補 = R3 段1 v2 と同じ(フォルダーでない・raster か vector・
  描いた画素 > 0・a v12 で落ちない)。非表示 = 画素の表の `self_shown` か `ancestors_shown` が 1 でない
- 年代札 = `work_id` の2つ目の区切り(例 `017_2017_x` → `2017`)。**制作の時期で版ではない**

出力は `data/census_full/r3/`(非公開・追跡しない)。
"""
import collections
import csv
import glob
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402
from stage_hearing import name_rule  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
OUTD = os.path.join(D, "r3")
MANIFESTS = os.path.join(ROOT, "..", "lineart-cleanup-delta", "data", "clip_pairs_v6", "clip_pairs", "**", "manifest.json")
WORK = os.path.join(D, "s_v6_pairs_page_name_rule_20261120.csv")
PIX = os.path.join(D, "full_clip_pixels_layers_merged.csv")
AV12 = os.path.join(D, "a_verdict_v12_20261126.csv")
KINDS = ("raster", "vector")


def norm(n):
    return unicodedata.normalize("NFKC", n or "").strip().casefold()


def is_ss(n):
    return norm(n) == "sketch set"


def is_variant(n):
    return not is_ss(n) and re.sub(r"[\s_\-・]", "", norm(n)) == "sketchset"


def main() -> int:
    print("[R3: sketch set フォルダーの数(Track R の問い合わせ)]")
    man = {}
    for f in glob.glob(MANIFESTS, recursive=True):
        for e in json.load(open(f, encoding="utf-8")):
            man[e["source_path"]] = e
    work = {r["page_path"]: r["work_id"] for r in csv.DictReader(open(WORK, encoding="utf-8"))}
    assert set(work) == set(man)
    ex = exclusions.load()
    pages = sorted(p for p in man if p not in ex)
    print(f"    対 v6 の頁 {len(man):,} → 恒久除外を外して {len(pages):,}(外した {len(man) - len(pages)})")
    ps = set(pages)
    c = db.connect()
    L = collections.defaultdict(dict)
    for p, i, n, fo, par, k in c.execute(
            "select l.page_path, l.layer_id, coalesce(l.name, ''), l.folder, l.parent_id, v.v_layer_kind "
            "from layers l join v_layer_kind v using (page_path, layer_id)").fetchall():
        if p in ps:
            L[p][i] = dict(name=n, folder=bool(fo), parent=par, kind=k)
    print(f"    点検: 構造 DB に層の無い頁 {sum(p not in L for p in pages)}")
    av = {(r["page_path"], int(r["layer_id"])): r["a_verdict_v12"]
          for r in csv.DictReader(open(AV12, encoding="utf-8")) if r["page_path"] in ps}
    pix = {(r["page_path"], int(r["layer_id"])): r
           for r in csv.DictReader(open(PIX, encoding="utf-8")) if r["page_path"] in ps}

    var_spell = collections.Counter()
    var_pages = collections.defaultdict(set)
    ss_spell = collections.Counter()
    prow, lrow = [], []
    anc_top = collections.Counter()
    why_not = collections.Counter()
    for p in pages:
        Lp = L[p]
        for i, x in Lp.items():
            if x["folder"] and is_variant(x["name"]):
                var_spell[x["name"]] += 1; var_pages[x["name"]].add(p)
            if x["folder"] and is_ss(x["name"]):
                ss_spell[x["name"]] += 1
        sk = set(man[p]["sketch_ids"])
        n_ss_folders = sum(x["folder"] and is_ss(x["name"]) for x in Lp.values())
        under = dict(all=0, nonfolder=0, cand=0, cand_hidden=0, cand_shiryou=0, cand_in_sketch_ids=0)
        out_sketch_cand = 0
        for i, x in Lp.items():
            anc, q = [], x["parent"]
            while q in Lp:
                anc.append(Lp[q]); q = Lp[q]["parent"]
            in_ss = any(a["folder"] and is_ss(a["name"]) for a in anc)
            r = pix.get((p, i))
            npx = int(r["n_px_a_gt0"]) if r and r["render_status"] == "描いた" and r["n_px_a_gt0"] not in ("", None) else 0
            if x["folder"]:
                why = "フォルダー"
            elif x["kind"] not in KINDS:
                why = f"raster か vector でない({x['kind']})"
            elif r is None:
                why = "画素の表に行が無い"
            elif npx == 0:
                why = "描いた画素 0 / 描画できなかった"
            elif av.get((p, i)) == "template_excluded":
                why = "a v12 で落ちる"
            else:
                why = ""
            cand = why == ""
            if not in_ss:
                out_sketch_cand += cand and name_rule(x["name"]) == "下絵"
                continue
            under["all"] += 1
            under["nonfolder"] += not x["folder"]
            if not x["folder"]:
                why_not[why or "候補"] += 1
            if not cand:
                continue
            hidden = not (r["self_shown"] == "1" and r["ancestors_shown"] == "1")
            shiryou = [a["name"] for a in anc if "資料" in a["name"]]
            under["cand"] += 1
            under["cand_hidden"] += hidden
            under["cand_shiryou"] += bool(shiryou)
            under["cand_in_sketch_ids"] += i in sk
            for a in shiryou:
                anc_top[a] += 1
            lrow.append(dict(page_path=p, work_id=work[p], year_tag=work[p].split("_")[1], layer_id=i,
                             layer_name=x["name"], ancestor_folders=" / ".join(a["name"] for a in reversed(anc)),
                             v_layer_kind=x["kind"], n_px_a_gt0=npx, hidden_self_or_ancestor=int(hidden),
                             name_rule=name_rule(x["name"]), ancestor_has_shiryou=int(bool(shiryou)),
                             in_v6_sketch_ids=int(i in sk), in_v6_line_ids=int(i in set(man[p]["line_ids"]))))
        prow.append(dict(page_path=p, work_id=work[p], year_tag=work[p].split("_")[1], n_sketch_set_folders=n_ss_folders,
                         has_sketch_set=int(n_ss_folders > 0),
                         has_variant_spelling=int(any(x["folder"] and is_variant(x["name"]) for x in Lp.values())),
                         under_all=under["all"], under_nonfolder=under["nonfolder"], under_cand=under["cand"],
                         under_cand_hidden=under["cand_hidden"], under_cand_shiryou=under["cand_shiryou"],
                         under_cand_in_sketch_ids=under["cand_in_sketch_ids"],
                         sketch_ids_under_sketch_set=int(under["cand_in_sketch_ids"] > 0),
                         sketch_name_cand_outside=out_sketch_cand))

    ss = [x for x in prow if x["has_sketch_set"]]
    print(f"\n[1] `sketch set` フォルダー(正規化してちょうど)を持つ頁: **{len(ss):,} / {len(prow):,}**"
          f"(作品フォルダー {len({x['work_id'] for x in ss})} / {len({x['work_id'] for x in prow})})")
    print("    綴り(生の名前)ごとのフォルダー数: " + " / ".join(f"{a!r} {b}" for a, b in ss_spell.most_common()))
    print("    揺れた綴り(本数に入れない): " + (" / ".join(f"{a!r} フォルダー {b}・頁 {len(var_pages[a])}" for a, b in var_spell.most_common()) or "0"))
    print(f"    1頁に2つ以上: {sum(x['n_sketch_set_folders'] > 1 for x in ss)} 頁")
    print("    年代札ごと(sketch set の在る頁 / 対の頁):")
    by_y = collections.defaultdict(lambda: [0, 0])
    for x in prow:
        by_y[x["year_tag"]][1] += 1; by_y[x["year_tag"]][0] += x["has_sketch_set"]
    for y in sorted(by_y):
        print(f"      {y:6s} {by_y[y][0]:5d} / {by_y[y][1]:5d}")
    print("    作品フォルダーごと(sketch set の在る頁が1つ以上の作品フォルダー、在る頁 / 対の頁):")
    by_w = collections.defaultdict(lambda: [0, 0])
    for x in prow:
        by_w[x["work_id"]][1] += 1; by_w[x["work_id"]][0] += x["has_sketch_set"]
    for w in sorted(by_w):
        if by_w[w][0]:
            print(f"      {w:32s} {by_w[w][0]:4d} / {by_w[w][1]:4d}")
    print(f"      (sketch set の無い作品フォルダー {sum(1 for w in by_w if not by_w[w][0])})")

    S = lambda k: sum(x[k] for x in ss)  # noqa: E731
    print(f"\n[2] sketch set の下の層({len(ss)} 頁の計): 全部 {S('under_all'):,} / フォルダーでない {S('under_nonfolder'):,} / "
          f"**候補 {S('under_cand'):,}** / うち非表示 {S('under_cand_hidden'):,}")
    print("    フォルダーでない層の候補でない理由(最初に当たったもの): " + " / ".join(f"{a} {b}" for a, b in why_not.most_common()))
    print(f"\n[3] 候補のうち祖先の名前に `資料` を含む: **{S('under_cand_shiryou'):,}** / {S('under_cand'):,}"
          f"(頁 {sum(x['under_cand_shiryou'] > 0 for x in ss)})")
    print("    祖先の名前の上位(候補の層ごとに、当たった祖先をすべて数える): " + " / ".join(f"{a!r} {b}" for a, b in anc_top.most_common(15)))
    print(f"\n[4] 候補のうち v6 の sketch_ids に入る: {S('under_cand_in_sketch_ids'):,} 層 / 頁ごと 1 = "
          f"{sum(x['sketch_ids_under_sketch_set'] for x in ss)} / 0 = {sum(not x['sketch_ids_under_sketch_set'] for x in ss)}")
    nss = [x for x in prow if not x["has_sketch_set"]]
    print(f"\n[5] sketch set の外で name_rule=下絵 の候補が在る頁: 全 {sum(x['sketch_name_cand_outside'] > 0 for x in prow):,} / {len(prow):,}"
          f"(sketch set の在る頁 {sum(x['sketch_name_cand_outside'] > 0 for x in ss)} / {len(ss)}、"
          f"無い頁 {sum(x['sketch_name_cand_outside'] > 0 for x in nss)} / {len(nss)})")
    os.makedirs(OUTD, exist_ok=True)
    for name, rows in (("r3_sketch_set_pages_20261201.csv", prow), ("r3_sketch_set_layers_20261201.csv", lrow)):
        with open(os.path.join(OUTD, name), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"    → data/census_full/r3/{name}({len(rows)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
