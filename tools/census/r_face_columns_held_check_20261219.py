#!/usr/bin/env python
"""**保留していた R の面の列 3本(panel-cut、12-12〜12-16)を census に載せる前の照合**(ユーザー 2026-12-19「OK」)。

R4d の縁の列(60行)/ R4o の列(51行)/ R4p の fringe_small(111行)。
照らすもの: sha(PC の返事の値)/ 行の数 / id 重複 / 鍵(pc_page_id, layer_id, panel_layer_id, panel_comp_idx, comp_idx)が
census の面の表 v1 に在り area が同じ / fringe 系・edge_soft・cover は 0〜1 / 空欄の数(列ごと)/
3本に共通の面で fringe の値が同じ(PC は 111/111 で同じと書いた)。数は PC の器具のもの。

    ./venv/bin/python tools/census/r_face_columns_held_check_20261219.py
"""
import collections, csv, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc17_r_columns")
FACES = os.path.join(ROOT, "data", "census_full", "panel_cut", "pc16_faces", "face_table_v1_20261210.jsonl")
TABLES = [  # (ファイル, sha, 行)
    ("r4d_edge_columns_20261212.csv", "e8ac807d1e5e21b61bc5aa82b74d142344f97d9bd97c9876146dbcadccc81bc1", 60),
    ("r4o_columns_20261215.csv", "491f41b74d94d483ba1240f382645bb0e21620ae45fc9211f8bbb01636bbb4e9", 51),
    ("r4p_fringe_small_20261216.csv", "574a7cb4c5fcfd1c10449e64eb8d63cea603f4dd4b1d8e8b24c86dd427172138", 111),
]
KEY = ("pc_page_id", "layer_id", "panel_layer_id", "panel_comp_idx", "comp_idx")
UNIT = ("fringe", "edge_soft", "cover_v2_3d_r3", "face_in_E_v2_3d_r3",
        "fringe_small_64", "fringe_small_256", "fringe_small_1024", "fringe_small_4096")


def main() -> int:
    bad = collections.Counter()
    data = {}
    for f, sha, n in TABLES:
        h = hashlib.sha256(open(os.path.join(P, f), "rb").read()).hexdigest()
        rows = list(csv.DictReader(open(os.path.join(P, f), encoding="utf-8")))
        data[f] = rows
        print(f"[{f}] sha256 {h[:16]}…(PC の返事の値と{'同じ' if h == sha else '違う'})/ 行 {len(rows)}(返事 {n})")
        bad[f"{f}: sha が違う"] += h != sha
        bad[f"{f}: 行の数が違う"] += len(rows) != n
        bad[f"{f}: id の重複"] += len(rows) - len({r["id"] for r in rows})
    want = {tuple(str(r[k]) for k in KEY) for rows in data.values() for r in rows}
    faces = {}
    for line in open(FACES, encoding="utf-8"):
        x = json.loads(line)
        k = tuple(str(x[k]) for k in KEY)
        if k in want:
            faces[k] = x
    for f, rows in data.items():
        miss = sum(tuple(str(r[k]) for k in KEY) not in faces for r in rows)
        diff = sum(str(faces[k]["area"]) != r["area"] for r in rows
                   for k in [tuple(str(r[x]) for x in KEY)] if k in faces)
        print(f"    鍵が面の表 v1 に無い {miss} / area が違う {diff}")
        bad[f"{f}: 鍵が面の表 v1 に無い"] += miss
        bad[f"{f}: area が面の表と違う"] += diff
        blank = {c: sum(r[c] == "" for r in rows) for c in rows[0]}
        print("    空欄のある列: " + (" / ".join(f"{c} {v}" for c, v in blank.items() if v) or "なし"))
        print("    空欄の行の id: " + " ".join(sorted({r["id"] for r in rows if any(r[c] == "" for c in ("fringe",) if c in r)})))
        for c in UNIT:
            if c in rows[0]:
                v = [float(r[c]) for r in rows if r[c] != ""]
                bad[f"{f}: {c} が 0〜1 の外"] += sum(not 0 <= x <= 1 for x in v)
        print("    list: " + " / ".join(f"{k} {v}" for k, v in sorted(collections.Counter(r["list"] for r in rows).items())))
    fr = collections.defaultdict(set)
    for rows in data.values():
        for r in rows:
            fr[tuple(str(r[k]) for k in KEY)].add(r["fringe"] if r["fringe"] == "" else f"{float(r['fringe']):.12g}")
    multi = [k for k in fr if sum(tuple(str(r[x]) for x in KEY) == k for rows in data.values() for r in rows) > 1]
    d = sum(len(fr[k]) > 1 for k in multi)
    print(f"\n  2本以上に在る面 {len(multi)} / fringe の値が揃わない {d} / 3本を合わせた面 {len(fr)}")
    bad["本をまたいで fringe が揃わない"] += d
    tot = sum(bad.values())
    for k, v in bad.items():
        if v:
            print(f"    違い: {k} {v}")
    print(f"  食い違い {tot}")
    return 1 if tot else 0


if __name__ == "__main__":
    sys.exit(main())
