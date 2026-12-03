# -*- coding: utf-8 -*-
"""記述(登録の前、棒なし): 他の作品 20 頁(抽出 12-03、`data/census/l_enclosed_fill_20_20261203/`)で、塗りの面を作り数える。

ユーザー 12-03: 対象は「線で囲われた面の塗り」(ベタでもトーンでも)。陰影(艶抜きの髪を含む)は外す。

面の作り方(ako6・ako7 の単位に寄せる。違いは名前を付けて書く):
- 塗りの源 = 表示されている(`visible_effective`)塗りつぶし層のマスク・トーンのマスク(>= 128)。**層ごとに**面を作る
  (ako6・ako7 は塗り層の和の `fill_mask(radius=4)`。ここは層のマスクそのもの —— 塗りつぶし層・トーンの形はマスクが持つ)
- コマ = 表示されているコマ枠フォルダーのマスクの 8 連結の島。面 = (層のマスク ∩ コマの島)の 8 連結成分、面積 >= 6,000
- 線 = 表示されている線画の層の和(α >= 128 かつ 灰 < 128)
- 落とすもの(理由別に数える): 非表示 / マスクが空 / マスクが画布の全部(塗りの範囲がマスクで決まらない)/ 6,000 未満(小片、数だけ)
面ごとに in_line・support・leak(`l45_describe_20261203.py` と同じ定義)。

    /home/sh1/deepl/lineart/venv/bin/python -W ignore tools/evaluation/l45_faces_other_works_20261203.py
"""
import collections
import csv
import glob
import json
import os

import cv2
import numpy as np

ROOT = '/home/sh1/deepl/lineart-fill-region'
SRC = f'{ROOT}/data/census/l_enclosed_fill_20_20261203'
IMG = f'{SRC}/l_enclosed_fill_20_20261203'
OUT = f'{ROOT}/results/l45_faces_other_works_20261203.json'
PAGES = f'{ROOT}/outbox/l_extract_pages_20261203.csv'
FLOOR = 6000
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def check_rows():
    return list(csv.DictReader(open(f'{SRC}/l_enclosed_fill_20_check_20261203.csv', encoding='utf-8-sig')))


def page_meta():
    rows = check_rows()
    paths = {r['page_id']: r['page_path'] for r in rows if r['kind'] == 'page'}
    work = {r['page_path']: (r['work'], r['year_tag']) for r in csv.DictReader(open(PAGES, encoding='utf-8'))}
    return rows, {p: (paths[p],) + work[paths[p]] for p in paths}


def load_page(pid, rows):
    """-> (線の bool, [コマの島の bool], [(kind, layer_id, mask bool)], 落とした数 Counter)。"""
    cut = collections.Counter()
    mine = [r for r in rows if r['page_id'] == pid and r['kind'] != 'page']
    H, W = int(mine[0]['canvas_h']), int(mine[0]['canvas_w'])
    L = np.zeros((H, W), bool)
    koma, fills = [], []
    for r in mine:
        f = f'{IMG}/{r["file"]}'
        vis = r['visible_effective'] == '1'
        if r['kind'] == 'line':
            if not vis:
                cut['線 非表示'] += 1
                continue
            a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            g = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
            L |= (a[..., 3] >= 128) & (g < 128)
        elif r['kind'] == 'frame_folder':
            if not vis:
                cut['コマ 非表示'] += 1
                continue
            m = cv2.imread(f, 0) >= 128
            n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
            koma += [lab == i for i in range(1, n)]
        else:
            kind = 'ベタ(塗りつぶし層)' if r['kind'] == 'fill_mask' else 'トーン'
            if not vis:
                cut[f'{kind} 非表示'] += 1
                continue
            if r['state'].startswith('空'):
                cut[f'{kind} マスクが空'] += 1
                continue
            m = cv2.imread(f, 0) >= 128
            if m.all():
                cut[f'{kind} マスクが画布の全部'] += 1
                continue
            if not m.any():
                cut[f'{kind} 128 以上が無い'] += 1
                continue
            fills.append((kind, int(r['layer_id']), m))
    return L, koma, fills, cut


def faces_of(L, koma, fills, cut):
    out = []
    for ki, K in enumerate(koma):
        ys, xs = np.where(K)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        Kc, Lc = K[y0:y1, x0:x1], L[y0:y1, x0:x1]
        near = cv2.dilate(Lc.astype(np.uint8), K3) > 0
        free = (~Lc & Kc).astype(np.uint8)
        _, lab = cv2.connectedComponents(free, connectivity=4)
        for kind, lid, M in fills:
            m = M[y0:y1, x0:x1] & Kc
            if not m.any():
                continue
            n, cl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                a = int(st[i, cv2.CC_STAT_AREA])
                if a < FLOOR:
                    cut[f'{kind} 小片(< {FLOOR})'] += 1
                    continue
                F = cl == i
                edge = F & ~(cv2.erode(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                lf = lab[F & (free > 0)]
                lf = lf[lf > 0]
                comp = int((lab == np.bincount(lf).argmax()).sum()) if lf.size else 0
                out.append(dict(kind=kind, layer=lid, koma=ki, box=[int(y0), int(y1), int(x0), int(x1)], comp=i,
                                area=a, in_line=float((F & Lc).sum() / a),
                                support=float((edge & near).sum() / max(1, edge.sum())), leak=float(comp / a)))
    return out


def face_mask(L, koma, fills, row):
    """UI 用: 行から面のマスク(コマの外接矩形の中)を作り直す。"""
    y0, y1, x0, x1 = row['box']
    M = [m for k, lid, m in fills if lid == row['layer']][0]
    m = M[y0:y1, x0:x1] & koma[row['koma']][y0:y1, x0:x1]
    _, cl = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    return cl == row['comp']


def main():
    rows, meta = page_meta()
    allf, cut = [], collections.Counter()
    for pid in sorted(meta):
        L, koma, fills, c = load_page(pid, rows)
        fs = faces_of(L, koma, fills, c)
        cut += c
        for f in fs:
            f.update(pid=pid, path=meta[pid][0], work=meta[pid][1], year=meta[pid][2])
        allf += fs
        print(f'{pid} {meta[pid][1]} {meta[pid][2]}  コマ {len(koma)}  塗りの層 {len(fills)}  面 {len(fs)}', flush=True)
    json.dump(allf, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print('\n落としたもの(理由別):')
    for k, v in sorted(cut.items()):
        print(f'  {v:5d}  {k}')
    for w in sorted({f['work'] for f in allf}):
        for kind in ('ベタ(塗りつぶし層)', 'トーン'):
            r = [f for f in allf if f['work'] == w and f['kind'] == kind]
            if not r:
                print(f'== {w} {kind} 面 0')
                continue
            sp = np.array([f['support'] for f in r]); il = np.array([f['in_line'] for f in r]); lk = np.array([f['leak'] for f in r])
            print(f'== {w} {kind} 面 {len(r)}  support の帯 [0,.3)[.3,.6)[.6,.85)[.85,1] '
                  f'{np.histogram(sp, bins=[0, .3, .6, .85, 1.01])[0].tolist()}  in_line 中央 {np.median(il):.2f}  '
                  f'漏れる(>2) {int((lk > 2).sum())}  漏れない(0<,<=2) {int(((lk > 0) & (lk <= 2)).sum())}')
    print(f'書いた: {OUT}(面 {len(allf)})')


if __name__ == '__main__':
    main()
