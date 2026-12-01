# -*- coding: utf-8 -*-
"""L43 の採点(登録 `doc/l43_panel_as_picture_registration_20261201.md`)。

照合・腕・棒は L41 の器具のまま(`L41.verdict` / `L41.read` / `L41.Pn`)。違うのは腕M の確率を
**コマごとの画**から取ること: `prob/<pid>__k<k>.png`(1/4 尺の切り出し)→ 1/4 尺の頁の空の画に置く → 原寸 → `∩ P`。
- IC2: L42 の6本の頁の確率をコマごとの道(切り出し → 置く → 原寸)で採点すると L42 の R・G・判定と一致
- 本体: L43 の見出しの6本(種 08・09・10)を 447(主)と保留 17 で採点し、L42 → L43 を並べる
- 記述: 種 11・12 が在れば、作品ごとに5種の G の幅を印字(見出しに入れない)/ 面の大きさ別の R(P2)

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l43_score_20261201.py
"""
import collections
import glob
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
from l39_prepare_20261108 import unpack                              # noqa: E402

ROOT = L41.ROOT
S.CACHE = f'{ROOT}/results/l42_cache'
L42RUNS = sorted(p for p in glob.glob(f'{ROOT}/results/l42_runs/test_*_seed*') if 'smoke' not in p)
L43RUNS = sorted(p for p in glob.glob(f'{ROOT}/results/l43_runs/test_*_seed*')
                 if 'smoke' not in p and os.path.exists(f'{p}/final.pth'))   # 走行中の置き場は読まない
HEAD_SEEDS = ('20261108', '20261109', '20261110')
PREV = json.load(open(f'{ROOT}/results/l42_score_20261130.json', encoding='utf-8'))
OUT = f'{ROOT}/results/l43_score_20261201.json'
BINS = [(0, .05, '<5%'), (.05, .25, '5〜25%'), (.25, .75, '25〜75%'), (.75, 9, '>=75%')]


def panel_probs(run, pg, tp, mode):
    """コマごとの原寸の bool(外接矩形の大きさ、∩P 前)のリスト。mode: 'l43' / 'l42ic'。"""
    out = []
    page4 = None
    if mode == 'l42ic':
        page4 = cv2.imread(f'{run}/prob/{pg["pid"]}.png', cv2.IMREAD_GRAYSCALE)
        assert page4 is not None and page4.shape == tp['shape4'], pg['pid']
    for pan, tpan in zip(pg['panels'], tp['panels']):
        assert pan['box'] == tpan['box']
        a0, a1, b0, b1 = tpan['c4']
        if mode == 'l42ic':
            crop = page4[a0:a1, b0:b1]
        else:
            crop = cv2.imread(f'{run}/prob/{pg["pid"]}__k{tpan["k"]}.png', cv2.IMREAD_GRAYSCALE)
            assert crop is not None and crop.shape == (a1 - a0, b1 - b0), (run, pg['pid'], tpan['k'])
        out.append(T.to_box(T.place(crop, tpan['c4'], tp['shape4']), pg['shape'], pan['box']))
    return out


def score_work(pages, tps, cat, pop, run, mode):
    """L41.score_work の腕M・NC1 の側と同じ記録(範囲の外の面の数え方も同じ)。面の大きさ別の当たりも返す。"""
    recs = collections.defaultdict(list)
    size = collections.Counter()
    for pg, tp in zip(pages, tps):
        probs = panel_probs(run, pg, tp, mode)
        for pan, pr in zip(pg['panels'], probs):
            P = unpack(pan['P'])
            gts = [unpack(t) for i, t in pan['faces'] if cat[i] in pop]
            outs = [unpack(t) for i, t in pan['faces'] if cat[i] not in pop]
            pm = pr & P
            for name, m in (('腕M 学習', pm), ('NC1 腕Mをずらす', S.shift(pm) & P)):
                big, _ = S.comps_ge(m)
                h, tp_ = S.match(big, gts, S.MAIN)
                n_out = 0
                if outs:
                    for p in big:
                        iou = lambda g: int((p & g).sum()) / (int(p.sum()) + int(g.sum()) - int((p & g).sum()))
                        if max((iou(g) for g in gts if int((p & g).sum())), default=0) >= S.MAIN:
                            continue
                        if any(iou(o) >= S.MAIN for o in outs if int((p & o).sum())):
                            n_out += 1
                recs[name].append(dict(n=len(gts), hit={S.MAIN: sorted(h)}, tp={S.MAIN: tp_},
                                       npred=len(big), nout=n_out))
                if name == '腕M 学習':
                    pa = int(P.sum())
                    for j, g in enumerate(gts):
                        fr = int(g.sum()) / pa
                        lab = next(b[2] for b in BINS if b[0] <= fr < b[1])
                        size[(lab, 'n')] += 1
                        size[(lab, 'hit')] += j in h
    return recs, size


def score(pages, tps, cat, pop, base, run, mode):
    rr, size = score_work(pages, tps, cat, pop, run, mode)
    M, Sx = rr['腕M 学習'], rr['NC1 腕Mをずらす']
    rm, G, lo, hi, nc1, r1, T_ = L41.verdict(base, M, Sx)
    pd = L41.Pn(M, drop=True)
    return dict(R=rm, Pn_drop=pd, G=G, lo=lo, hi=hi, nc1=nc1,
                verdict=L41.read(rm, pd, G, lo, hi, nc1, r1)), size


def sizeline(size):
    return ' / '.join(f'{b[2]} {size[(b[2], "hit")]}/{size[(b[2], "n")]}' for b in BINS)


def main():
    idx, cat, miss, _ = L41.categories()
    assert miss == 0
    out, ok2 = {}, True
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        tps = [pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl', 'rb')) for pg in pages]
        base = L41.score_work(pages, cat, {'std'})
        prev = PREV[work]['L42']
        print(f'\n===== 試験 {work}(標準 447 のうち {sum(r["n"] for r in base["腕1 全部塗る"])} 面)=====')
        print('自明な腕: ' + ' / '.join(f'{t} {L41.R(base[t]):.4f}' for t in L41.TRIV))
        res = {'IC2': {}, 'L43': {}, 'size': {}}
        for run in L42RUNS:
            tag = os.path.basename(run)
            if not tag.startswith(f'test_{work}_'):
                continue
            r, size = score(pages, tps, cat, {'std'}, base, run, 'l42ic')
            p = prev[tag]
            same = abs(r['R'] - p['R']) < 1e-9 and abs(r['G'] - p['G']) < 1e-9 and r['verdict'] == p['verdict']
            ok2 &= same
            res['IC2'][tag] = same
            res['size'][f'L42 {tag[-8:]}'] = {k[0] + ' ' + k[1]: v for k, v in size.items()}
            print(f'  L42 {tag[-8:]} 面の大きさ別(コマに対する面積): {sizeline(size)}')
        print(f'IC2(L42 の確率をコマごとの道で採点 = L42): {"PASS" if all(res["IC2"].values()) else "**FAIL**"}')
        if not all(res['IC2'].values()):
            continue
        print(f'{"種":10s} {"R L42→L43":>18} {"G L42→L43":>20} {"95% (L43)":>20} {"NC1":>7}  判定 L42 → L43')
        vs, gs_all = [], []
        for run in L43RUNS:
            tag = os.path.basename(run)
            if not tag.startswith(f'test_{work}_'):
                continue
            r, size = score(pages, tps, cat, {'std'}, base, run, 'l43')
            h, _ = score(pages, tps, cat, {'hold'}, base, run, 'l43') if work == 'ako7' else (None, None)
            seed = tag[-8:]
            head = seed in HEAD_SEEDS
            p = prev.get(tag)
            gs_all.append(r['G'])
            res['size'][f'L43 {seed}'] = {k[0] + ' ' + k[1]: v for k, v in size.items()}
            if head:
                r['dG'] = r['G'] - p['G']
                vs.append(r['verdict'])
                print(f'{seed:10s} {p["R"]:.4f} → {r["R"]:.4f}   {p["G"]:+.4f} → {r["G"]:+.4f}'
                      f'   ({r["lo"]:+.4f}〜{r["hi"]:+.4f}) {r["nc1"]:7.4f}  {p["verdict"]} → **{r["verdict"]}**'
                      + (f'  / 保留17 の R {h["R"]:.4f}' if h else ''))
            else:
                print(f'{seed:10s} (記述の種)     {r["R"]:.4f}   G {r["G"]:+.4f}   ({r["lo"]:+.4f}〜{r["hi"]:+.4f})'
                      f' {r["nc1"]:7.4f}  {r["verdict"]}(見出しに入れない)')
            print(f'           面の大きさ別: {sizeline(size)}')
            r['head_seed'] = head
            res['L43'][tag] = r
        if len(vs) == 3:
            hd = vs[0] if len(set(vs)) == 1 else '判定保留(種が割れた)'
            dg = sorted(x['dG'] for x in res['L43'].values() if x['head_seed'])
            print(f'C6 見出し: L42 {PREV[work]["headline"]} → **L43 {hd}** / G の差の中央 {dg[1]:+.4f}')
            res['headline'] = hd
        else:
            print(f'見出しの種がそろっていない({len(vs)}/3)—— 見出しを出さない')
        g42 = [prev[t]['G'] for t in prev]
        print(f'記述: G の幅 L42 3種 {max(g42) - min(g42):.4f} / L43 {len(gs_all)}種 '
              f'{(max(gs_all) - min(gs_all)) if gs_all else float("nan"):.4f}')
        out[work] = res
    print(f'\n**IC2 -> {"PASS" if ok2 else "FAIL —— 何も読まない"}**')
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}')


if __name__ == '__main__':
    main()
