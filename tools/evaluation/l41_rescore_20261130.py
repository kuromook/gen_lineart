# -*- coding: utf-8 -*-
"""L41: L39 の予測を「絵の面だけ」の面で採点し直す(登録 `doc/l41_l39_rescore_picture_only_registration_20261130.md`)。

照合・腕・確率画像・棒は L39 の器具 `l39_score_20261108.py` のまま(import して使う)。
変えるのは**各コマの正解の面の母集団**だけ: all(656、IC1)/ std(447)/ hold(保留 17)。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l41_rescore_20261130.py
"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l39_score_20261108 as S                                       # noqa: E402
import l40_picture_only_floor_20261129 as L40                       # noqa: E402
from l39_prepare_20261108 import CACHE, unpack                      # noqa: E402

ROOT = '/home/sh1/deepl/lineart-fill-region'
RUNS = sorted(p for p in glob.glob(f'{ROOT}/results/l39_runs/test_*_seed*') if 'smoke' not in p)
OLD = json.load(open(f'{ROOT}/results/l39_score.json'))
OUT = f'{ROOT}/results/l41_rescore_20261130.json'
MASK_HOLD = ('026_2019_ako7_ako7_page0131', {69, 70, 71, 72, 74, 75, 78, 79})
TRIV = ['腕0 塗らない', '腕1 全部塗る', '腕C 写す']


def categories():
    """rebuilt の添字 -> 'R1' / 'R2' / 'hold' / 'std'。IC2(鍵の1対1)を確かめる。"""
    idx = json.load(open(f'{CACHE}/_index.json'))
    sep = json.load(open(L40.SEP, encoding='utf-8'))
    key = {}
    for r in sep:
        k = (r['pid'], r['frame'], r['comp'], r['region'], r['origin'],
             r['piece_lid'] if r['origin'] == 'piece' else None, r['area'])
        assert k not in key, f'面プールの鍵が重複 {k}'
        key[k] = r
    cat, miss = {}, 0
    for i, (w, pid, fr, ci, gi, org, lid, a) in enumerate(idx['rebuilt']):
        r = key.get((pid, fr, ci, gi, org, lid, a))
        if r is None:
            miss += 1
            continue
        lay = r['piece_lid'] if r['origin'] == 'piece' else r['top_lid']
        why, _ = L40.classify(r['pid'], lay)
        if why.startswith('R1'):
            cat[i] = 'R1'
        elif why.startswith('R2'):
            cat[i] = 'R2'
        elif r['pid'] == MASK_HOLD[0] and lay in MASK_HOLD[1]:
            cat[i] = 'hold'
        else:
            cat[i] = 'std'
    return idx, cat, miss, len(sep)


def score_work(pages, cat, pop, run=None):
    """L39 の score_work と同じ。正解の面を pop(集合)の面だけにし、範囲の外の面に当たる予測を数える。"""
    recs = collections.defaultdict(list)
    for pg in pages:
        pred_page = S.prob_full(run, pg['pid'], pg['shape']) if run else None
        for pan in pg['panels']:
            y0, y1, x0, x1 = pan['box']
            P = unpack(pan['P'])
            gts = [unpack(t) for i, t in pan['faces'] if cat[i] in pop]
            outs = [unpack(t) for i, t in pan['faces'] if cat[i] not in pop]
            orc = unpack(pan['oracle'])
            arms = {}
            if run is None:
                arms['腕0 塗らない'] = np.zeros_like(P)
                arms['腕1 全部塗る'] = P
                arms['腕C 写す'] = unpack(pan['copy'])
                arms['天井'] = orc
            else:
                pm = pred_page[y0:y1, x0:x1] & P
                arms['腕M 学習'] = pm
                arms['NC1 腕Mをずらす'] = S.shift(pm) & P
            for name, m in arms.items():
                big, _ = S.comps_ge(m)
                h, tp = S.match(big, gts, S.MAIN)
                # 範囲の外の面に IoU >= .5 で当たり、正解の面に使われなかった予測
                n_out = 0
                if outs:
                    for p in big:
                        best_std = max((int((p & g).sum()) / (int(p.sum()) + int(g.sum()) - int((p & g).sum()))
                                        for g in gts if int((p & g).sum())), default=0)
                        if best_std >= S.MAIN:
                            continue
                        if any(int((p & o).sum()) / (int(p.sum()) + int(o.sum()) - int((p & o).sum())) >= S.MAIN
                               for o in outs if int((p & o).sum())):
                            n_out += 1
                recs[name].append(dict(n=len(gts), hit={S.MAIN: sorted(h)}, tp={S.MAIN: tp},
                                       npred=len(big), nout=n_out))
    return recs


def R(rs):
    return S.R(rs)


def Pn(rs, drop=False):
    p = sum(r['npred'] - (r['nout'] if drop else 0) for r in rs)
    return sum(r['tp'][S.MAIN] for r in rs) / p if p else float('nan')


def verdict(base, M, Sx):
    r1 = R(base['腕1 全部塗る'])
    T = max(R(base[t]) for t in TRIV)
    rm, rs_ = R(M), R(Sx)
    G = rm - T
    rng = np.random.default_rng(S.BOOT_SEED)
    npan = len(M)
    gs = []
    for _ in range(S.BOOT):
        ix = rng.integers(0, npan, npan)
        n = sum(M[i]['n'] for i in ix)
        if not n:
            continue
        rmb = sum(len(M[i]['hit'][S.MAIN]) for i in ix) / n
        tb = max(sum(len(base[t][i]['hit'][S.MAIN]) for i in ix) / n for t in TRIV)
        gs.append(rmb - tb)
    lo, hi = np.percentile(gs, [2.5, 97.5])
    return rm, G, float(lo), float(hi), rs_, r1, T


def read(rm, pm, G, lo, hi, nc1, r1):
    if nc1 > r1 + 0.05:
        return 'C4 NC1 が落ちた -> 何も読まない'
    if rm >= .5 and pm >= .5 and G >= .2:
        return 'C1 取り出せる'
    if G >= .10 and lo > 0:
        return 'C2 運ぶが届かない'
    if hi < .10:
        return 'C3 この定式化では運ばない'
    return '判定保留'


def main():
    idx, cat, miss, nsep = categories()
    print(f'IC2 鍵: キャッシュの面 {len(idx["rebuilt"])} / 面プール {nsep} / 結べない {miss}'
          f' -> **{"PASS" if miss == 0 and len(idx["rebuilt"]) == nsep == 656 else "FAIL —— 止める"}**')
    if miss:
        sys.exit(1)
    cc = collections.Counter(cat.values())
    ok3 = (cc['R1'], cc['R2'], cc['hold'], cc['std']) == (114, 78, 17, 447)
    print(f'IC3 振り分け: R1 {cc["R1"]} / R2 {cc["R2"]} / 保留 {cc["hold"]} / 標準 {cc["std"]}'
          f'  期待 114 / 78 / 17 / 447 -> **{"PASS" if ok3 else "FAIL —— 止める"}**')
    if not ok3:
        sys.exit(1)
    POPS = {'all': {'R1', 'R2', 'hold', 'std'}, 'std': {'std'}, 'hold': {'hold'}}
    out, ic1 = {}, True
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        # ---- 段 a: 混ざり物の割合
        n = collections.Counter(); area = collections.Counter(); orc = 0; excl = 0
        for pg in pages:
            for pan in pg['panels']:
                O = unpack(pan['oracle'])
                orc += int(O.sum())
                E = np.zeros_like(O)
                for i, t in pan['faces']:
                    m = unpack(t)
                    n[cat[i]] += 1
                    area[cat[i]] += int(m.sum())
                    if cat[i] in ('R1', 'R2'):
                        E |= m
                excl += int((E & O).sum())
        ta = sum(area.values())
        print(f'\n===== 試験 {work} =====')
        print('段 a 面: ' + ' / '.join(f'{k} {n[k]}(面積 {area[k] / ta:.1%})' for k in ('std', 'R1', 'R2', 'hold')))
        print(f'段 a 天井 F∩P の画素のうち、除外した面(R1・R2)の和に入る {excl:,} / {orc:,} = **{excl / orc:.1%}**')
        res = {'a': dict(n=dict(n), area=dict(area), oracle_px=orc, excl_px=excl)}
        for pname, pop in POPS.items():
            base = score_work(pages, cat, pop)
            line = (f'[{pname}] 面 {sum(r["n"] for r in base["腕1 全部塗る"])} / 腕0 {R(base["腕0 塗らない"]):.4f}'
                    f' / 腕1 {R(base["腕1 全部塗る"]):.4f} / 腕C {R(base["腕C 写す"]):.4f} / 天井 {R(base["天井"]):.4f}')
            print(line)
            rp = {}
            for run in RUNS:
                tag = os.path.basename(run)
                if not tag.startswith(f'test_{work}_'):
                    continue
                rr = score_work(pages, cat, pop, run)
                M, Sx = rr['腕M 学習'], rr['NC1 腕Mをずらす']
                if pname == 'hold':                    # 登録: 保留は R だけ(面 0 の作品は印字だけ)
                    nh = sum(r['n'] for r in M)
                    print(f'  {tag}: R {R(M):.4f}(面 {nh})' if nh else f'  {tag}: 保留の面 0')
                    rp[tag] = dict(R=R(M) if nh else None, n=nh)
                    continue
                rm, G, lo, hi, nc1, r1, T = verdict(base, M, Sx)
                pk, pd = Pn(M), Pn(M, drop=True)
                v = read(rm, pd if pname != 'all' else pk, G, lo, hi, nc1, r1)
                if pname == 'all':
                    o = OLD[work]['runs'][tag]
                    same = all(abs(a - b) < 1e-9 for a, b in
                               ((rm, o['R']), (pk, o['Pn']), (G, o['G']), (lo, o['lo']), (hi, o['hi']), (nc1, o['nc1'])))
                    same &= v == o['verdict']
                    ic1 &= same
                    print(f'  {tag}: R {rm:.4f} / Pn {pk:.4f} / G {G:+.4f} ({lo:+.4f}〜{hi:+.4f}) / NC1 {nc1:.4f}'
                          f' -> {v}  IC1 {"一致" if same else "**外れ**"}')
                elif pname == 'hold':
                    print(f'  {tag}: R {rm:.4f}(面 {sum(r["n"] for r in M)})')
                else:
                    print(f'  {tag}: R {rm:.4f} / Pn(外の面に当たる予測を分母から外す){pd:.4f}'
                          f' / Pn(残す){pk:.4f} / 外の面に当たった予測 {sum(r["nout"] for r in M)}'
                          f' / G {G:+.4f} (95% {lo:+.4f}〜{hi:+.4f}) / NC1 {nc1:.4f}(棒 <= {r1 + .05:.4f}) -> **{v}**')
                rp[tag] = dict(R=rm, Pn_drop=pd, Pn_keep=pk, G=G, lo=lo, hi=hi, nc1=nc1, verdict=v)
            if pname in ('all', 'std'):
                vs = [x['verdict'] for x in rp.values()]
                head = vs[0] if len(vs) == 3 and len(set(vs)) == 1 else '判定保留(種が割れた)'
                print(f'  C6 見出し [{pname}]: **{head}**')
                rp['headline'] = head
            res[pname] = rp
        out[work] = res
    print(f'\n**IC1(656 で L39 を再現)= {"PASS" if ic1 else "FAIL —— 何も読まない"}**')
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}')


if __name__ == '__main__':
    main()
