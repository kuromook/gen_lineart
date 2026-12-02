# -*- coding: utf-8 -*-
"""L42 と L43 の予測を、作者の塗りと並べて見る(目視用。採点ではない)。

コマごとに1枚: [作者の塗り | L42 の予測 | L43 の予測]。どの枠も原寸の線の層(黒)の上に重ねる。
- 作者の塗り: 標準の面 = 青 / 外した面(R1・R2・保留)= 灰
- 予測: 赤(閾 0.5 ∩ コマ)。当てた面(IoU >= 0.5)の輪郭 = 緑、外した標準の面の輪郭 = 青
- 種は 20261108(見出しの種)。**1/2 に縮めて並べる**(原寸の切り出しは求めに応じて別に出す)
コマの選び方(先に決める): 作品ごとに、標準の面の在るコマから `default_rng(20261202)` で 3 つ
+ 「L42 が当て L43 が外した面が最も多いコマ」1 つ。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l43_view_20261202.py
"""
import collections
import os
import pickle
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l39_prepare_20261108 as P39                                   # noqa: E402
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_score_20261201 as SC                                      # noqa: E402
import l43_panel_20261201 as T                                       # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

ROOT = L41.ROOT
OUT = f'{ROOT}/results/l43_view_20261202'
SEED = '20261108'
FONT = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 40)


def line_full(job, shape):
    pid, work, fz, lz, sel = job
    L = np.zeros(shape, bool)
    for lid, path, z in lz:
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if im is not None and im.shape == shape:
            L |= im < 128
    return L


def pane(Lc, fill_rgb_masks, outlines):
    img = np.full(Lc.shape + (3,), 255, np.uint8)
    for m, rgb, a in fill_rgb_masks:
        img[m] = (img[m] * (1 - a) + np.array(rgb) * a).astype(np.uint8)
    img[Lc] = 0
    for m, rgb in outlines:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, rgb, 12)
    return img


def main():
    os.makedirs(OUT, exist_ok=True)
    idx, cat, _, _ = L41.categories()
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    jobs = {j[0]: j for j in P39.drop_wip(P39.jobs(zz, fill, line), collections.Counter())}
    rng = np.random.default_rng(20261202)
    n_img = 0
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        tps = [pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl', 'rb')) for pg in pages]
        r42 = f'{ROOT}/results/l42_runs/test_{work}_seed{SEED}'
        r43 = f'{ROOT}/results/l43_runs/test_{work}_seed{SEED}'
        rows = []
        for pg, tp in zip(pages, tps):
            p42 = SC.panel_probs(r42, pg, tp, 'l42ic')
            p43 = SC.panel_probs(r43, pg, tp, 'l43')
            for k, pan in enumerate(pg['panels']):
                P = unpack(pan['P'])
                std = [unpack(t) for i, t in pan['faces'] if cat[i] == 'std']
                oth = [unpack(t) for i, t in pan['faces'] if cat[i] != 'std']
                if not std:
                    continue
                hs = {}
                preds = {}
                for nm, pr in (('L42', p42[k]), ('L43', p43[k])):
                    pm = pr & P
                    big, _ = S.comps_ge(pm)
                    h, _ = S.match(big, std, S.MAIN)
                    hs[nm], preds[nm] = h, pm
                rows.append(dict(pg=pg, k=k, pan=pan, P=P, std=std, oth=oth, hs=hs, preds=preds,
                                 lost=len(hs['L42'] - hs['L43'])))
        pick = sorted(rng.choice(len(rows), 3, replace=False).tolist())
        best = max(range(len(rows)), key=lambda i: (rows[i]['lost'], -i))
        chosen = [(i, '無作為') for i in pick] + ([(best, 'L42 が当て L43 が外した面が最多')] if best not in pick else [])
        for i, why in chosen:
            r = rows[i]
            pg, pan = r['pg'], r['pan']
            y0, y1, x0, x1 = pan['box']
            Lc = line_full(jobs[pg['pid']], tuple(pg['shape']))[y0:y1, x0:x1]
            out_P = ~r['P']
            A = pane(Lc, [(m, (60, 110, 230), .45) for m in r['std']] + [(m, (150, 150, 150), .45) for m in r['oth']]
                     + [(out_P, (225, 225, 225), 1.0)], [])
            panes = [A]
            for nm in ('L42', 'L43'):
                h = r['hs'][nm]
                panes.append(pane(Lc, [(r['preds'][nm], (230, 40, 40), .45), (out_P, (225, 225, 225), 1.0)],
                                  [(m, (0, 170, 0) if j in h else (60, 110, 230)) for j, m in enumerate(r['std'])]))
            gap = np.full((Lc.shape[0], 40, 3), 255, np.uint8)
            img = np.concatenate([panes[0], gap, panes[1], gap, panes[2]], 1)
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
            head = Image.new('RGB', (img.shape[1], 170), 'white')
            d = ImageDraw.Draw(head)
            ns = len(r['std'])
            d.text((10, 5), f'{work} {pg["pid"][-8:]} コマ{r["k"]}({why})  標準の面 {ns} / 外した面 {len(r["oth"])}  種 {SEED}  1/2 縮小',
                   fill='black', font=FONT)
            w3 = img.shape[1] // 3
            for j, t in enumerate(['作者の塗り(青=標準の面 / 灰=外した面)',
                                   f'L42 頁単位 当てた {len(r["hs"]["L42"])}/{ns}',
                                   f'L43 コマ単位 当てた {len(r["hs"]["L43"])}/{ns}']):
                d.text((10 + j * w3, 85), t, fill='black', font=FONT)
            full = np.concatenate([np.array(head), img], 0)
            n_img += 1
            fn = f'{OUT}/{n_img:02d}_{work}_{pg["pid"][-8:]}_k{r["k"]}.png'
            cv2.imwrite(fn, cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
            print(f'{fn}  {why}  標準 {ns}  L42 {len(r["hs"]["L42"])}  L43 {len(r["hs"]["L43"])}', flush=True)
    print('凡例: 赤 = 予測 / 緑の輪郭 = 当てた標準の面 / 青の輪郭 = 外した標準の面 / 淡い灰 = コマの外')


if __name__ == '__main__':
    main()
