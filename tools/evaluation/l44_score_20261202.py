# -*- coding: utf-8 -*-
"""L44 の採点(登録 `doc/l44_panel_size_registration_20261202.md`)。

照合・腕・棒は L43 の器具のまま(`l43_score_20261201.score`)。母集団は「残したコマ」(`l44_select.keep()`)。
- IC1 / IC1': 残したコマで、天井を腕 A の道(長辺 768)・腕 B の道(倍率 s)に通した R と頁の道の R
- IC3: L43 の6本を全部のコマで採点 = `results/l43_score_20261201.json`
- 主: 残したコマで L42・L43(比べる相手、採点し直し)と L44 腕 A・B を並べる
- 併記: L44 の重みで全部のコマ(447)を採点した数 / 種どうしの予測の画素 IoU(1/4 尺の切り出し、残したコマ)

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l44_score_20261202.py
"""
import glob
import itertools
import json
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_panel_20261201 as T                                       # noqa: E402
import l43_score_20261201 as SC                                      # noqa: E402
import l44_select_20261202 as SEL                                    # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

ROOT = L41.ROOT
S.CACHE = f'{ROOT}/results/l42_cache'
SEEDS = ('20261108', '20261109', '20261110')
L43J = json.load(open(f'{ROOT}/results/l43_score_20261201.json', encoding='utf-8'))
OUT = f'{ROOT}/results/l44_score_20261202.json'


def restrict(pages, tps, kept):
    P2, T2 = [], []
    for pg, tp in zip(pages, tps):
        ix = [i for i, p in enumerate(tp['panels']) if (pg['pid'], p['k']) in kept]
        if not ix:
            continue
        P2.append(dict(pg, panels=[pg['panels'][i] for i in ix]))
        T2.append(dict(tp, panels=[tp['panels'][i] for i in ix]))
    return P2, T2


def ceiling(pages, tps, cat, path, s):
    hit = n = 0
    for pg, tp in zip(pages, tps):
        F4u = pg['F4'].astype(np.uint8) * 255
        for pan, tpan in zip(pg['panels'], tp['panels']):
            if path == 'page':
                m = T.to_box(F4u, pg['shape'], pan['box'])
            else:
                Y = tpan['Y'].astype(bool)
                h, w = Y.shape
                back = (T.unfit(T.fit(Y, 'b'), h, w) if path == 'A' else
                        SEL.sunfit((SEL.sfit_any(Y.astype(np.float32), s) >= 0.5).astype(np.float32), h, w, s))
                m = T.to_box(T.place((np.clip(back, 0, 1) * 255 + .5).astype(np.uint8), tpan['c4'], tp['shape4']),
                             pg['shape'], pan['box'])
            m &= unpack(pan['P'])
            gts = [unpack(t) for i, t in pan['faces'] if cat[i] == 'std']
            big, _ = S.comps_ge(m)
            h_, _ = S.match(big, gts, S.MAIN)
            hit += len(h_)
            n += len(gts)
    return hit / n if n else float('nan'), hit, n


def runs(kind, work):
    pat = {'L42': f'{ROOT}/results/l42_runs/test_{work}_seed*', 'L43': f'{ROOT}/results/l43_runs/test_{work}_seed*',
           'A': f'{ROOT}/results/l44_runs/A_test_{work}_seed*', 'B': f'{ROOT}/results/l44_runs/B_test_{work}_seed*'}[kind]
    return sorted(p for p in glob.glob(pat) if 'smoke' not in p and p[-8:] in SEEDS
                  and (kind == 'L42' or os.path.exists(f'{p}/final.pth')))


def seed_iou(kind, work, pages, tps):
    masks = {}
    for run in runs(kind, work):
        ms = []
        for pg, tp in zip(pages, tps):
            page = cv2.imread(f'{run}/prob/{pg["pid"]}.png', 0) if kind == 'L42' else None
            for p in tp['panels']:
                a0, a1, b0, b1 = p['c4']
                c = page[a0:a1, b0:b1] if kind == 'L42' else cv2.imread(f'{run}/prob/{pg["pid"]}__k{p["k"]}.png', 0)
                ms.append((c >= 128) & p['Mp'].astype(bool))
        masks[run[-8:]] = ms
    out = []
    for a, b in itertools.combinations(sorted(masks), 2):
        i = sum(int((x & y).sum()) for x, y in zip(masks[a], masks[b]))
        u = sum(int((x | y).sum()) for x, y in zip(masks[a], masks[b]))
        out.append(i / u if u else float('nan'))
    return out


def block(name, kind, work, pages, tps, cat, base, prev=None, prev_name='L43'):
    vs, res = [], {}
    for run in runs(kind, work):
        r, _ = SC.score(pages, tps, cat, {'std'}, base, run, 'l42ic' if kind == 'L42' else 'l43')
        res[run[-8:]] = r
        vs.append(r['verdict'])
        pv = f'   ({prev_name} 同じ母集団 G {prev[run[-8:]]["G"]:+.4f})' if prev and run[-8:] in prev else ''
        print(f'  {name} {run[-8:]}  R {r["R"]:.4f}  G {r["G"]:+.4f} ({r["lo"]:+.4f}〜{r["hi"]:+.4f})'
              f'  NC1 {r["nc1"]:.4f}  -> {r["verdict"]}{pv}')
    head = (vs[0] if len(set(vs)) == 1 else '判定保留(種が割れた)') if len(vs) == 3 else f'種がそろっていない({len(vs)}/3)'
    print(f'  {name} 見出し: **{head}**')
    return dict(runs=res, headline=head)


def main():
    idx, cat, miss, _ = L41.categories()
    assert miss == 0
    kept, why, cut, s, _ = SEL.keep()
    out, ok3 = {'scale_B': s}, True
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        tps = [pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl', 'rb')) for pg in pages]
        # IC3
        base_all = L41.score_work(pages, cat, {'std'})
        for run in runs('L43', work):
            r, _ = SC.score(pages, tps, cat, {'std'}, base_all, run, 'l43')
            p = L43J[work]['L43'][os.path.basename(run)]
            ok3 &= abs(r['R'] - p['R']) < 1e-9 and abs(r['G'] - p['G']) < 1e-9 and r['verdict'] == p['verdict']
        kp, kt = restrict(pages, tps, kept)
        base = L41.score_work(kp, cat, {'std'})
        nface = sum(r['n'] for r in base['腕1 全部塗る'])
        print(f'\n===== 試験 {work} 残したコマ {sum(len(p["panels"]) for p in kp)} / 標準の面 {nface}'
              f'(全部 {sum(len(p["panels"]) for p in pages)} コマ・{sum(r["n"] for r in base_all["腕1 全部塗る"])} 面)=====')
        print('自明な腕(残したコマ): ' + ' / '.join(f'{t} {L41.R(base[t]):.4f}' for t in L41.TRIV)
              + f' / 天井 {L41.R(base["天井"]):.4f}')
        cp = ceiling(kp, kt, cat, 'page', s)
        ca = ceiling(kp, kt, cat, 'A', s)
        cb = ceiling(kp, kt, cat, 'B', s)
        okA = abs(ca[0] - cp[0]) <= 0.03
        print(f'IC1 天井を道に通した R: 頁の道 {cp[0]:.4f}({cp[1]}/{cp[2]})/ 腕 A {ca[0]:.4f}({ca[1]}/{ca[2]}) '
              f'差 {ca[0] - cp[0]:+.4f} -> {"PASS" if okA else "**FAIL**"} / '
              f"IC1' 腕 B(倍率 {s:.4f}){cb[0]:.4f}({cb[1]}/{cb[2]})= 腕 B の天井(印字だけ)")
        res = dict(n_panels=sum(len(p['panels']) for p in kp), n_faces=nface, ceiling=dict(page=cp, A=ca, B=cb),
                   IC1_A=okA)
        print('-- 比べる相手(残したコマで採点し直し)')
        res['L42'] = block('L42', 'L42', work, kp, kt, cat, base)
        res['L43'] = block('L43', 'L43', work, kp, kt, cat, base)
        print('-- L44(主)')
        res['A'] = block('腕A', 'A', work, kp, kt, cat, base, res['L43']['runs'])
        res['B'] = block('腕B', 'B', work, kp, kt, cat, base, res['A']['runs'], '腕A')
        print('-- 併記: L44 の重みで全部のコマ(447 の母集団)')
        res['A_all'] = block('腕A 全部', 'A', work, pages, tps, cat, base_all)
        res['B_all'] = block('腕B 全部', 'B', work, pages, tps, cat, base_all)
        print('-- 記述: 種どうしの予測の画素 IoU(残したコマ)')
        for k in ('L42', 'L43', 'A', 'B'):
            v = seed_iou(k, work, kp, kt)
            res[f'seed_iou_{k}'] = v
            print(f'  {k}: {np.round(v, 3).tolist()}')
        out[work] = res
    print(f'\n**IC3(L43 を全部のコマで再現)-> {"PASS" if ok3 else "FAIL —— 何も読まない"}**')
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print(f'書いた: {OUT}')


if __name__ == '__main__':
    main()
