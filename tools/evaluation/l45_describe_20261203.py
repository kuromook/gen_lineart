# -*- coding: utf-8 -*-
"""記述(登録の前。棒なし): 標準の面 447 について、塗る前(線の層)と塗った後(ベタの面)が分かるかを数える。

ユーザー 12-03「ベタと線画のうち、ベタが塗られるべき領域に既に塗られていたものがあった
これだとベタを流し込む前の形がわからないレイヤが含まれていることになる」。

面ごとに(原寸、コマの外接矩形の中):
- in_line  = |面 ∧ 線の墨| / |面|   … 線の層に塗りが既に入っている割合(高い = 塗る前の形が分からない)
- support  = 面の縁の画素のうち、線の墨から 3px 以内のものの割合(低い = 縁を線が支えていない = 隙間)
- leak     = 線だけを壁にした 4 連結の塗りつぶし(面の中の点から)の広がり / |面|(> 2 = 漏れる)
印字 `results/l45_describe_print_20261203.txt`。

    /home/sh1/deepl/lineart/venv/bin/python -W ignore tools/evaluation/l45_describe_20261203.py
"""
import collections
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '/home/sh1/deepl/lineart-fill-region/tools/evaluation')
import l39_prepare_20261108 as P39                                   # noqa: E402
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_view_20261202 as V                                        # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

S.CACHE = f'{L41.ROOT}/results/l42_cache'
OUT = f'{L41.ROOT}/results/l45_describe_20261203.json'
K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def main():
    idx, cat, miss, _ = L41.categories()
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    jobs = {j[0]: j for j in P39.drop_wip(P39.jobs(zz, fill, line), collections.Counter())}
    rows = []
    for work in ('ako6', 'ako7'):
        for pg in S.load_test(work):
            Lf = V.line_full(jobs[pg['pid']], tuple(pg['shape']))
            for k, pan in enumerate(pg['panels']):
                y0, y1, x0, x1 = pan['box']
                L = Lf[y0:y1, x0:x1]
                P = unpack(pan['P'])
                near = cv2.dilate(L.astype(np.uint8), K3) > 0
                free = (~L & P).astype(np.uint8)
                n, lab = cv2.connectedComponents(free, connectivity=4)
                for i, t in pan['faces']:
                    if cat[i] != 'std':
                        continue
                    F = unpack(t)
                    a = int(F.sum())
                    edge = F & ~(cv2.erode(F.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
                    lf = lab[F & (free > 0)]
                    if lf.size:
                        c = np.bincount(lf[lf > 0]).argmax() if (lf > 0).any() else 0
                        comp = int((lab == c).sum()) if c else 0
                    else:
                        comp = 0
                    rows.append(dict(work=work, pid=pg['pid'], k=k, face=int(i), area=a,
                                     in_line=float((F & L).sum() / a),
                                     support=float((edge & near).sum() / max(1, edge.sum())),
                                     leak=float(comp / a)))
            print(pg['pid'], len(rows), flush=True)
    json.dump(rows, open(OUT, 'w'), indent=0)
    for w in ('ako6', 'ako7'):
        r = [x for x in rows if x['work'] == w]
        il = np.array([x['in_line'] for x in r]); sp = np.array([x['support'] for x in r]); lk = np.array([x['leak'] for x in r])
        print(f'\n== {w} 標準の面 {len(r)}')
        print('in_line の 10 分位(件数, 0〜1):', np.histogram(il, bins=10, range=(0, 1))[0].tolist())
        print('support の 10 分位(件数, 0〜1):', np.histogram(sp, bins=10, range=(0, 1))[0].tolist())
        print(f'leak: 空(面の中に線の外が無い) {int((lk == 0).sum())} / <=2 {int(((lk > 0) & (lk <= 2)).sum())} / >2 {int((lk > 2).sum())}  中央 {np.median(lk):.1f}')
        for th in (0.1, 0.3, 0.5):
            m = il < th
            print(f'  in_line < {th}: 面 {int(m.sum())}  そのうち support 中央 {np.median(sp[m]) if m.any() else float("nan"):.3f}'
                  f'  漏れない(<=2) {int(((lk > 0) & (lk <= 2) & m).sum())}')


if __name__ == '__main__':
    main()
