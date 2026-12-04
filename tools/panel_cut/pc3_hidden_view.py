"""PC01 段1 の残り: 非表示のフォルダーを含む頁を原寸で見せる(ユーザー 12-04「OK」)。

線画の層(層の表の line_name_guess・見える層)の墨を合成し、PC02 の塊の縁を重ねる:
  青 = 見えるフォルダーの塊 / 赤 = 非表示のフォルダーの塊。縁の線は塊の内側 8px(原寸)。
出力 results/pc_hidden_view_20261204/(追跡外): 頁ごとに 全体(1/6 縮小、判定に使わない)と原寸 1:1 の切り出し。
"""
import json
import os
import re
import sys
from pathlib import Path

import cv2
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/pc_hidden_view_20261204"
LAYERS = ROOT / "data/census/panel_cut_layers_20261203/panel_cut_layers_20261203.csv"
PANELS = ROOT / "data/pc2/pc2_folder_panels_20261204.jsonl"
CROP = 1400


def layer_files(page):
    a = page.split("\\")[2:]
    a[-1] = a[-1][:-5]
    stem = "_".join(a)
    w = a[1]
    d = ROOT.parent / f"lineart/data/incoming_manuscript/{w}/all_layers"
    out = {}
    for f in os.listdir(d):
        m = re.match(r"\d+_(.+)_L(\d+)\.png", f)
        if m and m[1] == stem:
            out[int(m[2])] = d / f
    return stem, out


def main(pages):
    OUT.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    rows = [json.loads(l) for l in open(PANELS)]
    for page, crops in pages:
        stem, files = layer_files(page)
        lines = [int(r[0]) for r in c.execute(
            f"select layer_id from read_csv_auto('{LAYERS}', all_varchar=true) where page_path=? and role='line_name_guess' "
            "and self_shown='1' and ancestors_shown='1'", [page]).fetchall()]
        ink = None
        used = 0
        for lid in lines:
            if lid in files:
                a = cv2.imread(str(files[lid]), cv2.IMREAD_GRAYSCALE)
                ink = a if ink is None else np.minimum(ink, a)  # 層の画は白地に墨(255 = 紙)
                used += 1
        img = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
        prs = [r for r in rows if r["page_path"] == page]
        for r in sorted(prs, key=lambda r: not r["hidden"]):  # 赤を先に、青を上に
            m = cv2.imread(str(ROOT / r["mask_file"]) if not r["mask_file"].startswith("lineart/") else str(ROOT.parent / r["mask_file"]), cv2.IMREAD_GRAYSCALE)
            n, lab = cv2.connectedComponents((m >= 128).astype(np.uint8), connectivity=8)
            x0, y0, x1, y1 = r["bbox"]
            # 塊の番号は bbox で引く(上端→左端で並べ直しているので label の番号とは限らない)
            sub = lab[y0:y1, x0:x1]
            ids, cnt = np.unique(sub[sub > 0], return_counts=True)
            comp = (lab == ids[np.argmax(cnt)]).astype(np.uint8)
            edge = comp - cv2.erode(comp, np.ones((17, 17), np.uint8))
            img[edge > 0] = (0, 0, 255) if r["hidden"] else (255, 0, 0)
        print(f"{stem}: 線画の層 {used}/{len(lines)}・塊 {len(prs)}(非表示 {sum(r['hidden'] for r in prs)})")
        small = cv2.resize(img, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{stem}_overview_1of6.png"), small)
        for i, (cx, cy) in enumerate(crops):
            x, y = max(0, cx - CROP // 2), max(0, cy - CROP // 2)
            cv2.imwrite(str(OUT / f"{stem}_native_x{x}_y{y}.png"), img[y:y + CROP, x:x + CROP])


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    main([(p["page"], p["crops"]) for p in spec])
