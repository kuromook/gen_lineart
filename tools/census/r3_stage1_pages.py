#!/usr/bin/env python
"""**R3 段1: 対 v6 から試しの10頁と、頁ごとの候補の層の表**(Track R の依頼 `note_census_order_r3_stage1_pages_20261130.md`。
登録は R の木 `config/prereg_r3_page_sketch_line_sets_20261130.md`(`1fa6203`)。ユーザーが発注を承認(11-30))。

census は引くだけ。**画の発注はしない**(表を見てから R がユーザーの承認を取る)。

- 母集団: 対 v6 の manifest の頁(S の木の `data/clip_pairs_v6` を読むだけ。R の note の 1,742 と数が違えば印字する)
- 門(落とした数を理由別に、最初に当たったもので数える。規律9):
  1. 恒久除外(`author_exclusions.csv`。ポートフォリオの8頁を含む)
  2. **a 札が頁ごと付いた頁** = フォルダーでない層がすべて a v12 の `template_excluded`(census の今の版 v12)
  3. R の過去の聞き取りに出た頁(便A・便B・便A 主81/R1b 学習244・R4・便R2a/b/c の鍵の頁)
- 層: (a) 画素のある(`n_px_a_gt0` > 0)`name_rule`=下絵 の層(フォルダーでない)が v6 の `sketch_ids` に入っていない頁 → 5 /
  (b) それ以外 → 5。**`random.Random(1)`**。層ごとに頁を並べて混ぜ、上から取る。1作品フォルダーから1頁まで(10頁を通して)。
  層の順は (a) → (b)。取った後で同じ乱数の続きで10頁を混ぜる
- 頁の表(R へ)と鍵の表(どちらの層か。R は画面に使わない)を分ける
- 候補の層の表: 10頁の全層。候補 = フォルダーでない・raster・`n_px_a_gt0` > 0・a v12 で落ちない。
  候補でない層は理由を書いて残す(最初に当たったもの)。新しい画素の列は作らない
- **`--v2`**(R の返事 `reply_census_r_r3_stage1_vector_20261130.md`、登録 追補1): 候補の種別を「raster か vector」に広げる。
  10頁は同じ(同じ種・同じ手順で引き直し、前の頁の表と一致を確かめる)。出力は `_v2`、前の表は消さない。前後の候補の数を頁ごとに印字(規律10)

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
from stage_hearing import name_rule  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
OUTD = os.path.join(D, "r3")
MANIFESTS = os.path.join(ROOT, "..", "lineart-cleanup-delta", "data", "clip_pairs_v6", "clip_pairs", "**", "manifest.json")
WORK = os.path.join(D, "s_v6_pairs_page_name_rule_20261120.csv")
PIX = os.path.join(D, "full_clip_pixels_layers_merged.csv")
AV12 = os.path.join(D, "a_verdict_v12_20261126.csv")
PAST = {"便A": "hearing_round2_a_key_20261110.csv", "便B": "hearing_round2_b_key_20261110.csv",
        "便A 主81・R1b 学習244": "r2_train325_keys_20261128.csv", "R4 30": "r4_film_nashi_hearing_key_20261120.csv",
        "便R2a(前)": "r2a_stage_hearing_key_20261128.csv", "便R2a(後)": "r2a_stage_hearing_key_v2_20261128.csv",
        "便R2b(前)": "r2b_stage_hearing_key_20261129.csv", "便R2b(後)": "r2b_stage_hearing_key_v2_20261129.csv",
        "便R2c": "r2c_stage_hearing_key_20261129.csv"}
WANT = (("a", 5), ("b", 5))
SEED = 1


def main(v2: bool = False) -> int:
    kinds = ("raster", "vector") if v2 else ("raster",)
    print(f"[R3 段1(Track R の依頼)] 種 random.Random({SEED})")
    man = {}
    for f in glob.glob(MANIFESTS, recursive=True):
        for e in json.load(open(f, encoding="utf-8")):
            assert e["source_path"] not in man
            man[e["source_path"]] = e
    print(f"    対 v6 の manifest の頁 {len(man):,}(R の note は 1,742 と書く。差 {1742 - len(man)})")
    work = {r["page_path"]: r["work_id"] for r in csv.DictReader(open(WORK, encoding="utf-8"))}
    assert set(work) == set(man), "作品フォルダーの表と manifest の頁が合わない"

    c = db.connect()
    L = collections.defaultdict(dict)
    for p, i, n, fo, par, z, k in c.execute(
            "select l.page_path, l.layer_id, coalesce(l.name, ''), l.folder, l.parent_id, l.z_global, v.v_layer_kind "
            "from layers l join v_layer_kind v using (page_path, layer_id)").fetchall():
        if p in man:
            L[p][i] = dict(name=n, folder=bool(fo), parent=par, z=z, kind=k)
    nodb = [p for p in man if p not in L]
    print(f"    点検: 構造 DB に層の無い頁 {len(nodb)}")
    av = {}
    for r in csv.DictReader(open(AV12, encoding="utf-8")):
        if r["page_path"] in man:
            av[(r["page_path"], int(r["layer_id"]))] = r["a_verdict_v12"]
    pix = {}
    for r in csv.DictReader(open(PIX, encoding="utf-8")):
        if r["page_path"] in man:
            pix[(r["page_path"], int(r["layer_id"]))] = r
    past = collections.defaultdict(set)
    for lab, f in PAST.items():
        for r in csv.DictReader(open(os.path.join(D, f), encoding="utf-8")):
            past[r["page_path"]].add(lab)
    ex = exclusions.load()

    def npx(p, i):
        r = pix.get((p, i))
        return int(r["n_px_a_gt0"]) if r and r["render_status"] == "描いた" and r["n_px_a_gt0"] not in ("", None) else 0

    drop = collections.Counter()
    pastlab = collections.Counter()
    keep = []
    for p in sorted(man):
        if p in ex:
            drop["1 恒久除外"] += 1; continue
        if p in nodb:
            drop["0 構造 DB に層が無い"] += 1; continue
        nf = [i for i, x in L[p].items() if not x["folder"]]
        if nf and all(av.get((p, i)) == "template_excluded" for i in nf):
            drop["2 a 札が頁ごと(フォルダーでない層がすべて a v12 template_excluded)"] += 1; continue
        if past[p]:
            drop["3 R の過去の聞き取りに出た頁"] += 1
            for lab in past[p]:
                pastlab[lab] += 1
            continue
        keep.append(p)
    print(f"    門: {len(man):,} → **{len(keep):,} 頁**(最初に当たった理由で数える)")
    for k in sorted(drop):
        print(f"      {drop[k]:5d}  {k}")
    print("      3 の内訳(1頁が複数の便に出れば各便に数える): " + " / ".join(f"{a} {b}" for a, b in pastlab.most_common()))

    strat = {}
    for p in keep:
        sk = set(man[p]["sketch_ids"])
        hit = [i for i, x in L[p].items()
               if not x["folder"] and name_rule(x["name"]) == "下絵" and npx(p, i) > 0 and i not in sk]
        strat[p] = "a" if hit else "b"
    for s, _ in WANT:
        ps = [p for p in keep if strat[p] == s]
        print(f"    層 ({s}): {len(ps):,} 頁 / 作品フォルダー {len({work[p] for p in ps})}")

    rng = random.Random(SEED)
    picks, used = [], set()
    for s, want in WANT:
        cand = sorted(p for p in keep if strat[p] == s)
        rng.shuffle(cand)
        got, skip = [], 0
        for p in cand:
            if len(got) >= want:
                break
            if work[p] in used:
                skip += 1; continue
            used.add(work[p]); got.append((p, s))
        print(f"    層 ({s}): 標本 {len(got)}/{want}(1作品フォルダー1頁の上限で飛ばした {skip})")
        assert len(got) == want
        picks += got
    rng.shuffle(picks)
    assert len({work[p] for p, _ in picks}) == 10

    os.makedirs(OUTD, exist_ok=True)
    rows_p, rows_k, rows_l = [], [], []
    for n, (p, s) in enumerate(picks, 1):
        pid = f"r3_{n:02d}"
        rows_p.append(dict(page_id=pid, page_path=p, work_id=work[p]))
        rows_k.append(dict(page_id=pid, page_path=p, stratum=s))
        e = man[p]
        lid, sid = set(e["line_ids"]), set(e["sketch_ids"])
        ncand = 0
        why_n = collections.Counter()
        for i, x in sorted(L[p].items(), key=lambda t: t[1]["z"]):
            anc, q = [], x["parent"]
            while q in L[p]:
                anc.append(L[p][q]["name"]); q = L[p][q]["parent"]
            r = pix.get((p, i))
            a = av.get((p, i), "")
            if x["folder"]:
                why = "フォルダー"
            elif x["kind"] not in kinds:
                why = f"{' か '.join(kinds)} でない({x['kind']})"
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
            rows_l.append(dict(page_id=pid, page_path=p, layer_id=i, z_global=x["z"], layer_name=x["name"],
                               ancestor_folders=" / ".join(reversed(anc)), v_layer_kind=x["kind"],
                               n_px_a_gt0=npx(p, i) if r else "",
                               self_shown=r["self_shown"] if r else "", ancestors_shown=r["ancestors_shown"] if r else "",
                               name_rule=name_rule(x["name"]), a_verdict_v12=a,
                               in_v6_line_ids=int(i in lid), in_v6_sketch_ids=int(i in sid),
                               candidate=int(why == ""), not_candidate_reason=why))
        print(f"    {pid}: 層 {len(L[p])} → 候補 **{ncand}**(" + " / ".join(f"{k} {v}" for k, v in why_n.most_common() if k != "候補") + ")")
    if v2:
        for name, rows in (("r3_stage1_pages_20261130.csv", rows_p), ("r3_stage1_pages_key_20261130.csv", rows_k)):
            old = list(csv.DictReader(open(os.path.join(OUTD, name), encoding="utf-8")))
            same = old == [{k: str(v) for k, v in r.items()} for r in rows]
            print(f"    点検: {name} が前の表と一致: {same}")
            assert same
        old = collections.Counter(r["page_id"] for r in csv.DictReader(open(os.path.join(OUTD, "r3_stage1_layers_20261130.csv"), encoding="utf-8")) if r["candidate"] == "1")
        new = collections.Counter(r["page_id"] for r in rows_l if r["candidate"] == 1)
        print("    候補の数 前(raster だけ)→ 後(raster か vector): " + " / ".join(f"{k} {old[k]}→{new[k]}" for k in sorted(new | old))
              + f" / 計 {sum(old.values())}→{sum(new.values())}")
        outs = (("r3_stage1_layers_v2_20261130.csv", rows_l),)
    else:
        outs = (("r3_stage1_pages_20261130.csv", rows_p), ("r3_stage1_pages_key_20261130.csv", rows_k),
                ("r3_stage1_layers_20261130.csv", rows_l))
    for name, rows in outs:
        with open(os.path.join(OUTD, name), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"    → data/census_full/r3/{name}({len(rows)} 行、非公開)")
    tot = collections.Counter(x["not_candidate_reason"] or "候補" for x in rows_l)
    print("    10頁の計: " + " / ".join(f"{k} {v}" for k, v in tot.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main("--v2" in sys.argv))
