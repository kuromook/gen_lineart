#!/usr/bin/env python
"""**R3 段2: 対 v6 から20頁(2便に割る)と、頁ごとの候補の層の表**(Track R の依頼 `note_census_order_r3_stage2_pages_20261201.md`。
登録 `config/prereg_r3_page_sketch_line_sets_20261130.md` 追補2、ユーザー 12-01「おｋ」)。

census は引くだけ。**画の発注はしない**(表を見てから R がユーザーの承認を取る)。

- 母集団: 対 v6 の manifest の頁(1,726)。門(最初に当たった理由で数える): 恒久除外 / a 札が頁ごと(a v12。フォルダーでない層が
  すべて `template_excluded`。段1 と同じ読み)/ R の過去の聞き取りの頁(段1 の門の9便 + 段1 の10頁)
- 層: (s) `sketch set` を持つ頁(`r3_sketch_set_count.py` と同じ述語)15 / (n) 持たない頁 5。**`random.Random(2)`**。
  層ごとに頁を並べて混ぜ、上から取る。層の順は (s) → (n)。1作品フォルダーから1頁まで(20頁を通して)
- 便: 層の中で引いた順に、便1 = (s) 先頭7・(n) 先頭3 / 便2 = (s) 残り8・(n) 残り2。便の中は同じ乱数の続きで混ぜ、
  `page_id` は便1 → 便2 の順に r3s2_01〜20
- 候補の層の表: 段1 v2 と同じ列・同じ候補の定義 + `under_sketch_set`・`ancestor_has_shiryou`(数え上げと同じ述語)

出力は `data/census_full/r3/`(非公開・追跡しない)。
"""
import collections
import csv
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402
from r3_sketch_set_count import is_ss  # noqa: E402
from r3_stage1_pages import PAST  # noqa: E402
from stage_hearing import name_rule  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
OUTD = os.path.join(D, "r3")
MANIFESTS = os.path.join(ROOT, "..", "lineart-cleanup-delta", "data", "clip_pairs_v6", "clip_pairs", "**", "manifest.json")
WORK = os.path.join(D, "s_v6_pairs_page_name_rule_20261120.csv")
PIX = os.path.join(D, "full_clip_pixels_layers_merged.csv")
AV12 = os.path.join(D, "a_verdict_v12_20261126.csv")
STAGE1 = os.path.join(OUTD, "r3_stage1_pages_20261130.csv")
KINDS = ("raster", "vector")
WANT = (("s", 15, 7), ("n", 5, 3))   # (層, 数, 便1 に割る数)
SEED = 2


def main() -> int:
    print(f"[R3 段2(Track R の依頼)] 種 random.Random({SEED})")
    man = {}
    for f in glob.glob(MANIFESTS, recursive=True):
        for e in json.load(open(f, encoding="utf-8")):
            man[e["source_path"]] = e
    work = {r["page_path"]: r["work_id"] for r in csv.DictReader(open(WORK, encoding="utf-8"))}
    assert set(work) == set(man)
    print(f"    対 v6 の manifest の頁 {len(man):,}")
    c = db.connect()
    L = collections.defaultdict(dict)
    for p, i, n, fo, par, z, k in c.execute(
            "select l.page_path, l.layer_id, coalesce(l.name, ''), l.folder, l.parent_id, l.z_global, v.v_layer_kind "
            "from layers l join v_layer_kind v using (page_path, layer_id)").fetchall():
        if p in man:
            L[p][i] = dict(name=n, folder=bool(fo), parent=par, z=z, kind=k)
    av = {(r["page_path"], int(r["layer_id"])): r["a_verdict_v12"]
          for r in csv.DictReader(open(AV12, encoding="utf-8")) if r["page_path"] in man}
    pix = {(r["page_path"], int(r["layer_id"])): r
           for r in csv.DictReader(open(PIX, encoding="utf-8")) if r["page_path"] in man}
    past = collections.defaultdict(set)
    for lab, f in PAST.items():
        for r in csv.DictReader(open(os.path.join(D, f), encoding="utf-8")):
            past[r["page_path"]].add(lab)
    for r in csv.DictReader(open(STAGE1, encoding="utf-8")):
        past[r["page_path"]].add("R3 段1")
    ex = exclusions.load()

    def npx(p, i):
        r = pix.get((p, i))
        return int(r["n_px_a_gt0"]) if r and r["render_status"] == "描いた" and r["n_px_a_gt0"] not in ("", None) else 0

    drop, pastlab, keep = collections.Counter(), collections.Counter(), []
    for p in sorted(man):
        if p in ex:
            drop["1 恒久除外"] += 1; continue
        if p not in L:
            drop["0 構造 DB に層が無い"] += 1; continue
        nf = [i for i, x in L[p].items() if not x["folder"]]
        if nf and all(av.get((p, i)) == "template_excluded" for i in nf):
            drop["2 a 札が頁ごと(a v12)"] += 1; continue
        if past[p]:
            drop["3 R の過去の聞き取りの頁(段1 の10頁を含む)"] += 1
            for lab in past[p]:
                pastlab[lab] += 1
            continue
        keep.append(p)
    print(f"    門: {len(man):,} → **{len(keep):,} 頁**(最初に当たった理由で数える)")
    for k in sorted(drop):
        print(f"      {drop[k]:5d}  {k}")
    print("      3 の内訳(1頁が複数に出れば各々に数える): " + " / ".join(f"{a} {b}" for a, b in pastlab.most_common()))
    strat = {p: "s" if any(x["folder"] and is_ss(x["name"]) for x in L[p].values()) else "n" for p in keep}
    for s, _, _ in WANT:
        ps = [p for p in keep if strat[p] == s]
        print(f"    層 ({s}): {len(ps):,} 頁 / 作品フォルダー {len({work[p] for p in ps})}")

    rng = random.Random(SEED)
    used = set()
    batch = {1: [], 2: []}
    for s, want, b1 in WANT:
        cand = sorted(p for p in keep if strat[p] == s)
        rng.shuffle(cand)
        got, skip = [], 0
        for p in cand:
            if len(got) >= want:
                break
            if work[p] in used:
                skip += 1; continue
            used.add(work[p]); got.append(p)
        print(f"    層 ({s}): 標本 {len(got)}/{want}(1作品フォルダー1頁の上限で飛ばした {skip})→ 便1 {b1} / 便2 {want - b1}")
        assert len(got) == want
        batch[1] += [(p, s) for p in got[:b1]]
        batch[2] += [(p, s) for p in got[b1:]]
    for b in (1, 2):
        rng.shuffle(batch[b])
    picks = [(b, p, s) for b in (1, 2) for p, s in batch[b]]
    assert len({work[p] for _, p, _ in picks}) == 20

    rows_p, rows_k, rows_l = [], [], []
    tot = collections.Counter()
    for n, (b, p, s) in enumerate(picks, 1):
        pid = f"r3s2_{n:02d}"
        rows_p.append(dict(page_id=pid, batch=b, page_path=p, work_id=work[p]))
        rows_k.append(dict(page_id=pid, batch=b, page_path=p, stratum=s))
        e = man[p]
        lid, sid = set(e["line_ids"]), set(e["sketch_ids"])
        ncand, why_n = 0, collections.Counter()
        for i, x in sorted(L[p].items(), key=lambda t: t[1]["z"]):
            anc, q = [], x["parent"]
            while q in L[p]:
                anc.append(L[p][q]); q = L[p][q]["parent"]
            r = pix.get((p, i))
            a = av.get((p, i), "")
            if x["folder"]:
                why = "フォルダー"
            elif x["kind"] not in KINDS:
                why = f"raster か vector でない({x['kind']})"
            elif r is None:
                why = "画素の表に行が無い"
            elif npx(p, i) == 0:
                why = "描いた画素 0" if r["render_status"] == "描いた" else f"描画できなかった({r['render_status']})"
            elif a == "template_excluded":
                why = "a v12 で落ちる(template_excluded)"
            else:
                why = ""
            ncand += why == ""
            why_n[why or "候補"] += 1
            tot[why or "候補"] += 1
            rows_l.append(dict(page_id=pid, page_path=p, layer_id=i, z_global=x["z"], layer_name=x["name"],
                               ancestor_folders=" / ".join(a_["name"] for a_ in reversed(anc)), v_layer_kind=x["kind"],
                               n_px_a_gt0=npx(p, i) if r else "",
                               self_shown=r["self_shown"] if r else "", ancestors_shown=r["ancestors_shown"] if r else "",
                               name_rule=name_rule(x["name"]), a_verdict_v12=a,
                               in_v6_line_ids=int(i in lid), in_v6_sketch_ids=int(i in sid),
                               candidate=int(why == ""), not_candidate_reason=why,
                               under_sketch_set=int(any(a_["folder"] and is_ss(a_["name"]) for a_ in anc)),
                               ancestor_has_shiryou=int(any("資料" in a_["name"] for a_ in anc))))
        cl = [r for r in rows_l if r["page_id"] == pid and r["candidate"] == 1]
        print(f"    {pid}(便{b}): 層 {len(L[p])} → 候補 **{ncand}**(sketch set の下 {sum(r['under_sketch_set'] for r in cl)}・"
              f"祖先に資料 {sum(r['ancestor_has_shiryou'] for r in cl)})")
    print("    20頁の計: " + " / ".join(f"{k} {v}" for k, v in tot.most_common()))
    for b in (1, 2):
        print(f"    便{b}: 候補 {sum(1 for r in rows_l if r['candidate'] == 1 and rows_p[int(r['page_id'][-2:]) - 1]['batch'] == b)}")
    for name, rows in (("r3_stage2_pages_20261201.csv", rows_p), ("r3_stage2_pages_key_20261201.csv", rows_k),
                       ("r3_stage2_layers_20261201.csv", rows_l)):
        with open(os.path.join(OUTD, name), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"    → data/census_full/r3/{name}({len(rows)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
