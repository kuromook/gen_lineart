"""PC02: 決定論のコマの表を全頁に。登録 doc/pc02_register_folder_panels_all_20261204.md

器具は PC01 段1(tools/panel_cut/pc1_mask_to_panels.py の components)と同じ。
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc1_mask_to_panels import CONN, components, norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "census_db/manuscripts.duckdb"
PC0 = ROOT / "data/pc0/pc0_folders_20261203.csv"
# (点検の表, 束)。便1b は作り直した 34層の新しい版(走行前に届いた。登録の追補)
DELIVERIES = [
    (ROOT / "data/census/pc1_koma_masks_20261204/pc_order1_koma_masks_check_20261203.csv",
     ROOT / "data/census/pc1_koma_masks_20261204/pc_order1_koma_masks_20261203", "order1"),
    (ROOT / "data/census/pc1b_stale34_20261204/pc_order1b_stale34_check_20261204.csv",
     ROOT / "data/census/pc1b_stale34_20261204/pc_order1b_stale34_20261204", "order1b"),
]
OUT = ROOT / "data/pc2"
INSTRUMENT = "pc2_folder_panels v1"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    c.execute(f"attach '{DB}' as s (read_only)")
    kf = {(r[0], r[1]): r[2:] for r in c.execute(
        "select page_path, layer_id, components::varchar, components_offset::varchar, reextracted_offset, reextracted_zlib, file "
        "from s.koma_frames").fetchall()}
    pc0 = {(r[0], int(r[1])): r for r in c.execute(
        f"select page_path, layer_id, mark, visible, wk, era from read_csv_auto('{PC0}')").fetchall()}

    jobs = []  # (page, lid, path, how, source, bar, expect)
    # ベクターの行の照合先: 抽出側の作り直しの器具の表(offset4 の版が優先)。点検の表の area_offset_db はこの行では空
    rb = {}
    for fn in ("koma_rebuild_20261029.csv", "koma_rebuild_offset4_20261029.csv"):
        with open(ROOT.parent / "lineart-census/inbox" / fn, newline="") as f:
            for r in csv.DictReader(f):
                # 器具の表は1層に2行(method = polygon / bbox)。画は polygon の行(census 12-04)。v1 の初回は bbox の行で上書きしていた
                if r["method"] == "polygon" and r["area"] and r["n_components"]:  # 面積が空の行は照合先なし
                    rb[(r["page_path"], int(r["layer_id"]))] = (int(r["area"]), int(r["n_components"]))
    delivered = set()
    for check, bundle, tag in DELIVERIES:
        with open(check, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["page_path"], int(r["layer_id"]))
                delivered.add(key)
                if r["state"] != "写した":
                    jobs.append((*key, None, None, f"{tag} {r['kind']}", "no_image", r["note"]))
                    continue
                how = "vector_polygon" if r["kind"].startswith(("mask_unreadable", "no_row")) else "folder_mask"
                jobs.append((*key, bundle / r["file"], how, f"{tag} {r['kind']} ({r['copied_from']})",
                             "offset" if how == "folder_mask" else "area", rb.get(key)))
    local = {}
    for w in ("ako6", "ako7"):
        d = ROOT.parent / f"lineart/data/incoming_manuscript/{w}/koma"
        for fn in os.listdir(d):
            if "_komaL" in fn:
                local[fn.split("_", 1)[1]] = d / fn
    for (page, lid), v in kf.items():
        file = v[4]
        if not file or file.split("_", 1)[1] not in local or (page, lid) not in pc0 or (page, lid) in delivered:
            continue
        if v[2] or v[3]:
            jobs.append((page, lid, None, None, "local stale", "stale_local_reextracted", None))
        else:
            jobs.append((page, lid, local[file.split("_", 1)[1]], "folder_mask", "local incoming_manuscript (dataset_koma_all)", "raw", None))

    from multiprocessing import Pool
    paths = [j[2] for j in jobs if j[2] is not None]
    with Pool(8) as pool:
        got = dict(zip(paths, pool.map(components, paths, chunksize=8)))
    tally = Counter()
    rows = []
    for page, lid, path, how, source, bar, expect in jobs:
        p = pc0.get((page, lid))
        era = p[5] if p else "?"
        if path is None:
            tally[("dropped", bar, era)] += 1
            continue
        comps, vals, _shape = got[path]
        if bar == "offset":
            ok = comps == norm(kf[(page, lid)][1])
        elif bar == "raw":
            ok = comps == norm(kf[(page, lid)][0])
        else:
            ok = expect is not None and (sum(d["area"] for d in comps), len(comps)) == expect
        if not ok:
            tally[("dropped", f"check_mismatch {how}", era)] += 1
            print("   check_mismatch:", page, lid, how, len(comps))
            continue
        full = vals == {255}
        tally[("kept", how, era)] += 1
        if full:
            tally[("mark", "full_canvas", era)] += 1
        h = sha(path)
        for i, d in enumerate(comps):
            rows.append({"page_path": page, "layer_id": lid, "comp_idx": i, "how": how, "bbox": d["bbox"],
                         "area": d["area"], "mask_file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path.relative_to(ROOT.parent)),
                         "mask_sha256": h, "hidden": (not p[3]) if p else None, "full_canvas": full,
                         "source": source, "connectivity": CONN, "instrument": INSTRUMENT,
                         "work": p[4] if p else None, "era": era, "pc0_mark": p[2] if p else None})

    print("PC02 決定論のコマの表(層の数)")
    for k in sorted(tally):
        print("   ", " | ".join(k), "|", tally[k])
    with open(OUT / "pc2_folder_panels_20261204.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c.execute(f"create table R as select * from read_json_auto('{OUT}/pc2_folder_panels_20261204.jsonl')")

    def show(t, q):
        print(f"\n[{t}]")
        for r in c.execute(q).fetchall():
            print("   ", " | ".join(str(x) for x in r))
    show("塊の行 × how × 年代 × 非表示(行 / フォルダー / 頁)",
         "select how, era, hidden, count(*), count(distinct (page_path, layer_id)), count(distinct page_path) from R group by all order by 1,2,3")
    show("頁ごと: 見える塊の数の分布 × how × 年代(頁数。見える塊が1つ以上の頁)",
         """select how, era, n, count(*) from (select page_path, how, era, count(*) n from R where not hidden group by all)
            group by all order by 1,2,3""")
    show("全部 255(full_canvas)の塊", "select how, era, hidden, work, count(*) from R where full_canvas group by all")
    for how in ("folder_mask", "vector_polygon"):
        a = np.array([r["area"] for r in rows if r["how"] == how])
        if len(a):
            print(f"\n    {how} 塊の面積 分位 0/1/5/50/95/100%:", [int(np.percentile(a, q)) for q in (0, 1, 5, 50, 95, 100)],
                  " <10,000:", int((a < 10000).sum()), " <100,000:", int((a < 100000).sum()))
    show("作品ごと(年代, 作品, how, 見える塊のある頁, 見える塊)",
         """select era, work, how, count(distinct page_path) filter (where not hidden), count(*) filter (where not hidden)
            from R group by all order by 1, 4 desc""")
    print(f"\n→ {OUT}/pc2_folder_panels_20261204.jsonl(追跡外)")


if __name__ == "__main__":
    main()
