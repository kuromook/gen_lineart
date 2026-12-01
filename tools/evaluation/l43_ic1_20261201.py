# -*- coding: utf-8 -*-
"""L43 IC1(追補1 の版): 天井を 768 のコマの道に通した R と、1/4 尺の頁の道(L39/L42)に通した R を標準 447 で比べる。

期待: 差が作品ごとに ±0.03 以内(器具の道の違いで面が落ちないこと)。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l43_ic1_20261201.py
"""
import sys, pickle, numpy as np
sys.path.insert(0, '/home/sh1/deepl/lineart-fill-region/tools/evaluation')
import l39_score_20261108 as S
S.CACHE='/home/sh1/deepl/lineart-fill-region/results/l42_cache'
import l41_rescore_20261130 as L41, l43_panel_20261201 as T
from l39_prepare_20261108 import unpack
idx, cat, miss, _ = L41.categories()
pan_R = {}
for work in ('ako6','ako7'):
    pages = S.load_test(work)
    base = L41.score_work(pages, cat, {'std'})
    hit=n=0; lostpx=totpx=0
    for pg in pages:
        tp = pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl','rb'))
        for pan, tpan in zip(pg['panels'], tp['panels']):
            assert pan['box']==tpan['box']
            Y=tpan['Y'].astype(bool); h,w=Y.shape
            back=(T.unfit(T.fit(Y,'b'),h,w)*255+.5).astype(np.uint8)
            m = T.to_box(T.place(back, tpan['c4'], tp['shape4']), pg['shape'], pan['box']) & unpack(pan['P'])
            orc = unpack(pan['oracle']); lostpx += int((orc & ~m).sum()); totpx += int(orc.sum())
            gts=[unpack(t) for i,t in pan['faces'] if cat[i]=='std']
            big,_=S.comps_ge(m); hh,_=S.match(big,gts,S.MAIN)
            hit+=len(hh); n+=len(gts)
    pan_R[work] = hit / n
    print(work, f'天井 R {L41.R(base["天井"]):.4f} / 768 を通した天井 R {hit/n:.4f} ({hit}/{n}) / 天井の画素の落ち {lostpx/totpx:.2%}')
print('--- 頁の道(L39/L42): F4 を原寸へ双線形 >=128 ∩ P')
for work in ('ako6','ako7'):
    pages = S.load_test(work); hit=n=0
    for pg in pages:
        F4u=(pg['F4'].astype(np.uint8)*255)
        for pan in pg['panels']:
            m = T.to_box(F4u, pg['shape'], pan['box']) & unpack(pan['P'])
            gts=[unpack(t) for i,t in pan['faces'] if cat[i]=='std']
            big,_=S.comps_ge(m); hh,_=S.match(big,gts,S.MAIN); hit+=len(hh); n+=len(gts)
    d = pan_R[work] - hit / n
    ok = abs(d) <= 0.03
    print(work, f'1/4 尺を通した天井 R {hit/n:.4f} ({hit}/{n}) / コマの道 − 頁の道 {d:+.4f} -> {"PASS" if ok else "**FAIL**"}')
