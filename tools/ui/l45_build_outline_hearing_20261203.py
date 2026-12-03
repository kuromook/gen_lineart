# -*- coding: utf-8 -*-
"""聞き取り v2(12-03 ユーザー「今目視UIででているレイヤは囲まれた領域のベタではなく、陰影を表現しているベタで目的にしているものではない」で問いを替えた): 線で囲われた面の塗りか陰影か。v1: ベタの外形を線で描いているか(ユーザー 12-03「サンプルとして今見せられているものはおそらく１のパターンだ
このタイプのものは検証できないので除外する」)。代わりの列 support(面の縁で線の墨から 3px 以内の割合)が
作者の分類を再現するかを確かめる(規律13)。**support の値は画面に出さない**(条例11)。

面 20: 標準の面 447 のうち in_line < 0.3 から、support の4つの帯 [0,.3) [.3,.6) [.6,.9) [.9,1] ごとに 5 面
(`default_rng(20261206)`、作品は混ぜて選び札に書く)。絵 2 枚: 線の層だけ / 線の層 + ベタ(青)。原寸。
出力 `data/l45_outline_20261203/`(追跡しない)。

    /home/sh1/deepl/lineart/venv/bin/python tools/ui/l45_build_outline_hearing_20261203.py
    /home/sh1/deepl/lineart/venv/bin/python tools/ui/interview_server.py data/l45_outline_20261203/questions.json --lan --port 8795
"""
import collections
import json
import os
import sys

import cv2
import numpy as np

ROOT = '/home/sh1/deepl/lineart-fill-region'
sys.path.insert(0, f'{ROOT}/tools/evaluation')
import l39_prepare_20261108 as P39                                   # noqa: E402
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_view_20261202 as V                                        # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

S.CACHE = f'{ROOT}/results/l42_cache'
OUT = f'{ROOT}/data/l45_outline_20261203'
BANDS = [(0, .3), (.3, .6), (.6, .9), (.9, 1.01)]
MARGIN = 150


def main():
    os.makedirs(f'{OUT}/img', exist_ok=True)
    rows = json.load(open(f'{ROOT}/results/l45_describe_20261203.json'))
    rng = np.random.default_rng(20261206)
    pick = []
    for lo, hi in BANDS:
        c = [r for r in rows if r['in_line'] < 0.3 and lo <= r['support'] < hi]
        print(f'帯 [{lo}, {hi}) 候補 {len(c)}')
        pick += [c[i] for i in rng.choice(len(c), 5, replace=False)]
    order = rng.permutation(len(pick))                               # 帯の順を画面に出さない
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    jobs = {j[0]: j for j in P39.drop_wip(P39.jobs(zz, fill, line), collections.Counter())}
    pages = {pg['pid']: pg for w in ('ako6', 'ako7') for pg in S.load_test(w)}
    items, key = [], []
    for n, j in enumerate(order):
        r = pick[j]
        pg = pages[r['pid']]
        pan = pg['panels'][r['k']]
        y0, y1, x0, x1 = pan['box']
        L = V.line_full(jobs[pg['pid']], tuple(pg['shape']))[y0:y1, x0:x1]
        F = [unpack(t) for i, t in pan['faces'] if i == r['face']][0]
        ys, xs = np.where(F)
        a0, a1 = max(0, ys.min() - MARGIN), min(F.shape[0], ys.max() + MARGIN)
        b0, b1 = max(0, xs.min() - MARGIN), min(F.shape[1], xs.max() + MARGIN)
        only = np.full(F.shape + (3,), 255, np.uint8)
        only[L] = 0
        both = only.copy()
        both[F] = (230, 170, 120)
        both[L] = 0
        iid = f'{n + 1:02d}_{r["work"]}_{r["pid"][-8:]}_k{r["k"]}_f{r["face"]}'
        for tag, im in (('line', only), ('fill', both)):
            cv2.imwrite(f'{OUT}/img/{iid}_{tag}.png', im[a0:a1, b0:b1])
        items.append(dict(id=iid, version='v2', note=f'{r["work"]} {r["pid"][-8:]} コマ{r["k"]} 面{r["face"]}',
                          images=[dict(src=f'img/{iid}_line.png', caption='線の層だけ(黒)'),
                                  dict(src=f'img/{iid}_fill.png', caption='線の層 + このベタの面(青)', target=True)]))
        key.append(dict(id=iid, support=r['support'], in_line=r['in_line'], leak=r['leak']))
        print(iid, flush=True)
    spec = dict(
        interview_id='l45_outline_20261203',
        question='この塗り(青)は、線で囲われた面を塗ったものですか、陰影を表したものですか?',
        unit='青の塗りの面1つ',
        decides='「線で囲われた面の塗り」(検討の対象)と「陰影」(トーンの陰影と同じ群、対象外)を機械で見分ける列が、あなたの分類を再現するか',
        choices=[dict(value='enclosed', label='線で囲われた面の塗り', help='対象。白い抜き(ツヤ)が在ってもよい'),
                 dict(value='shade', label='陰影', help='対象外。トーンの陰影と同じ群'),
                 dict(value='mixed', label='混ざっている', help='一部は囲われた面、一部は陰影')],
        items=items)
    json.dump(spec, open(f'{OUT}/questions.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump(key, open(f'{ROOT}/results/l45_outline_key_20261203.json', 'w'), indent=1)   # 鍵は画面の外
    print(f'書いた: {OUT}/questions.json({len(items)} 面)')


if __name__ == '__main__':
    main()
