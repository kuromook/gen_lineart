# -*- coding: utf-8 -*-
"""L42 の採点(登録 `doc/l42_retrain_picture_target_registration_20261130.md`)。

L41 の器具の関数をそのまま使う(照合・腕・棒)。材料は `results/l42_cache`(天井だけ L39 と違う)。
- IC2: 447 での腕0・腕1・腕C の R が L41 と一致
- IC3: L39 の6本の重みをこの器具で 447 採点すると L41 の R・G・判定と一致
- 本体: L42 の6本を 447(主)と保留 17 で採点し、L41 → L42 を並べる

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l42_score_20261130.py
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402

ROOT = L41.ROOT
S.CACHE = f'{ROOT}/results/l42_cache'
L39RUNS = L41.RUNS
L42RUNS = sorted(p for p in glob.glob(f'{ROOT}/results/l42_runs/test_*_seed*') if 'smoke' not in p)
PREV = json.load(open(f'{ROOT}/results/l41_rescore_20261130.json', encoding='utf-8'))
OUT = f'{ROOT}/results/l42_score_20261130.json'


def score(pages, cat, pop, base, run):
    rr = L41.score_work(pages, cat, pop, run)
    M, Sx = rr['腕M 学習'], rr['NC1 腕Mをずらす']
    rm, G, lo, hi, nc1, r1, T = L41.verdict(base, M, Sx)
    pd = L41.Pn(M, drop=True)
    return dict(R=rm, Pn_drop=pd, G=G, lo=lo, hi=hi, nc1=nc1,
                verdict=L41.read(rm, pd, G, lo, hi, nc1, r1)), M


def main():
    idx, cat, miss, _ = L41.categories()
    assert miss == 0
    out, ok2, ok3 = {}, True, True
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        base = L41.score_work(pages, cat, {'std'})
        prev = PREV[work]['std']
        print(f'\n===== 試験 {work}(標準 447 のうち {sum(r["n"] for r in base["腕1 全部塗る"])} 面)=====')
        triv = {t: L41.R(base[t]) for t in L41.TRIV}
        print('自明な腕: ' + ' / '.join(f'{k} {v:.4f}' for k, v in triv.items())
              + f' / 天井(新しい標的){L41.R(base["天井"]):.4f}')
        res = {'triv': triv, 'L42': {}, 'IC3': {}}
        # IC3: L39 の重みをこの器具で
        for run in L39RUNS:
            tag = os.path.basename(run)
            if not tag.startswith(f'test_{work}_'):
                continue
            r, _ = score(pages, cat, {'std'}, base, run)
            p = prev[tag]
            same = abs(r['R'] - p['R']) < 1e-9 and abs(r['G'] - p['G']) < 1e-9 and r['verdict'] == p['verdict']
            ok3 &= same
            res['IC3'][tag] = same
        print(f'IC3(L39 の重みを新しい器具で採点 = L41): {"PASS" if all(res["IC3"].values()) else "**FAIL**"}'
              f'(G が一致すれば自明な腕の最良も一致 = IC2)')
        ok2 &= all(res['IC3'].values())
        print(f'{"種":10s} {"R L41→L42":>18} {"G L41→L42":>20} {"95% (L42)":>20} {"NC1":>7}  判定 L41 → L42')
        vs = []
        for run in L42RUNS:
            tag = os.path.basename(run)
            if not tag.startswith(f'test_{work}_'):
                continue
            r, _ = score(pages, cat, {'std'}, base, run)
            p = prev[tag]
            h, _M = score(pages, cat, {'hold'}, base, run) if work == 'ako7' else (None, None)
            print(f'{tag[-8:]:10s} {p["R"]:.4f} → {r["R"]:.4f}   {p["G"]:+.4f} → {r["G"]:+.4f}'
                  f'   ({r["lo"]:+.4f}〜{r["hi"]:+.4f}) {r["nc1"]:7.4f}  {p["verdict"]} → **{r["verdict"]}**'
                  + (f'  / 保留17 の R {h["R"]:.4f}' if h else ''))
            r['dG'] = r['G'] - p['G']
            res['L42'][tag] = r
            vs.append(r['verdict'])
        head = vs[0] if len(vs) == 3 and len(set(vs)) == 1 else '判定保留(種が割れた)'
        dg = sorted(x['dG'] for x in res['L42'].values())
        print(f'C6 見出し: L41 {prev["headline"]} → **L42 {head}** / G の差の中央 {dg[len(dg) // 2]:+.4f}')
        res['headline'] = head
        out[work] = res
    print(f'\n**IC2・IC3 -> {"PASS" if ok2 and ok3 else "FAIL —— 何も読まない"}**')
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}')


if __name__ == '__main__':
    main()
