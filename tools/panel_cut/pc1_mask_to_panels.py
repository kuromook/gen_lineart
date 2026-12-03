"""PC01 段1: フォルダーのマスク → 塊(コマの候補)。登録 doc/pc01_register_deterministic_cut_20261203.md

器具の定義は抽出側の答え(inbox/reply_pc1_koma_masks_answers_20261203.md)に合わせる:
  mask = 画素 >= 128 / cv2.connectedComponentsWithStats(connectivity=8) / bbox = [x0, y0, x1, y1)(x1・y1 は含まない)
  / 塊の並びは上端、次に左端。
器具の点検(棒、登録どおり): 手元の画から数えた塊の数・bbox・area が、構造 DB の「その画が当たる列」と食い違い 0。
  両方の列に照らして印字する。手元の画は 10-25 の全数(dataset_koma_all)の版で `components` に当たる(抽出側の答え 1)。
v1 の初版は components_offset だけを棒にしていて 7層で止まった(2026-12-04、結果を見た後に直した。work_log)。
作り直した層(reextracted_offset / _zlib)は手元の画が古いので行を作らず、理由 `stale_local_reextracted` で数えて落とす。
"""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import cv2
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "census_db/manuscripts.duckdb"
PC0 = ROOT / "data/pc0/pc0_folders_20261203.csv"
OUT = ROOT / "data/pc1"
INSTRUMENT = "pc1_mask_to_panels v1"
CONN = 8


def components(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a.ndim == 3:
        a = a[..., 0]
    vals = set(np.unique(a).tolist())
    m = (a >= 128).astype(np.uint8)
    n, _lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=CONN)
    comps = [{"bbox": [int(x), int(y), int(x + w), int(y + h)], "area": int(ar)}
             for x, y, w, h, ar in st[1:]]
    comps.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
    return comps, vals, a.shape


def norm(js):
    return [{"bbox": list(d["bbox"]), "area": int(d["area"])} for d in json.loads(js)] if js else []


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    local = {}
    for w in ("ako6", "ako7"):
        d = ROOT.parent / f"lineart/data/incoming_manuscript/{w}/koma"
        for f in os.listdir(d):
            if "_komaL" in f:
                local[f.split("_", 1)[1]] = d / f
    c = duckdb.connect()
    c.execute(f"attach '{DB}' as s (read_only)")
    rows = c.execute("select page_path, layer_id, file, n_components, n_components_offset, components::varchar, "
                     "components_offset::varchar, reextracted_offset, reextracted_zlib from s.koma_frames where error is null").fetchall()
    pc0 = {(r[0], r[1]): r for r in c.execute(
        f"select page_path, layer_id, mark, visible, wk, era from read_csv_auto('{PC0}')").fetchall()}

    tally = Counter()
    diffs = []
    out_rows = []
    small = []
    for page, lid, file, nc, nco, cj, coj, rex, rez in rows:
        key = file.split("_", 1)[1] if file else None
        if key not in local:
            continue
        tally["matched"] += 1
        comps, vals, shape = components(local[key])
        if not vals <= {0, 255}:
            tally["values_not_0_255"] += 1
        m_off = comps == norm(coj)
        m_raw = comps == norm(cj)
        tally[f"match_offset={m_off} match_raw={m_raw} reextracted={bool(rex) or bool(rez)}"] += 1
        if not m_raw:
            diffs.append((page, lid, file, len(comps), nc, m_off))
            continue
        if rex or rez:
            tally["dropped: stale_local_reextracted"] += 1
            continue
        p = pc0.get((page, lid))
        if p is None:
            tally["not_in_layer_table"] += 1
            continue
        sha = hashlib.sha256(local[key].read_bytes()).hexdigest()
        for i, d in enumerate(comps):
            small.append(d["area"])
            out_rows.append({"page_path": page, "layer_id": lid, "comp_idx": i, "how": "folder_mask",
                             "bbox": d["bbox"], "area": d["area"], "mask_file": str(local[key].relative_to(ROOT.parent)),
                             "mask_sha256": sha, "hidden": not p[3], "pc0_mark": p[2], "source": "local incoming_manuscript (koma_frames.file, prefix stripped)",
                             "connectivity": CONN, "instrument": INSTRUMENT, "work": p[4], "era": p[5]})

    print("PC01 段1 器具の点検(手元 ako6・ako7)")
    for k, v in sorted(tally.items()):
        print(f"    {k}: {v}")
    print(f"    components(手元の画が当たる列)と食い違う層: {len(diffs)}")
    for d in diffs[:20]:
        print("      ", d)
    if diffs:
        print("棒に届かない(食い違い 0 でない)→ 表を作らず止まる")
        sys.exit(1)
    pages = {r["page_path"] for r in out_rows}
    print(f"\n棒に届いた(components と食い違い 0)。行 {len(out_rows)} / 頁 {len(pages)} / フォルダー {len({(r['page_path'], r['layer_id']) for r in out_rows})}")
    print("    hidden の行:", sum(r["hidden"] for r in out_rows), " 見える行:", sum(not r["hidden"] for r in out_rows))
    a = np.array(small)
    print("    塊の面積(画素)の分位 0/1/5/25/50/75/100%:", [int(np.percentile(a, q)) for q in (0, 1, 5, 25, 50, 75, 100)])
    for t in (100, 1000, 10000, 100000):
        print(f"    面積 < {t}: {int((a < t).sum())}")
    with open(OUT / "pc1_panels_ako6_ako7_20261204.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {OUT}/pc1_panels_ako6_ako7_20261204.jsonl(追跡外)")


if __name__ == "__main__":
    main()
