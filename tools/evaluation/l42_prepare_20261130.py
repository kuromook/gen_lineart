# -*- coding: utf-8 -*-
"""L42 の材料(登録 `doc/l42_retrain_picture_target_registration_20261130.md`)。

L39 の材料 `results/l39_cache/<pid>.pkl` を写し、**標的 `F4` と各コマの天井 `oracle` だけ**を
「R1(道に effect)・R2(描き文字の推測 N)に当たる塗り層を抜いた和」で作り直して
`results/l42_cache/` に書く。入力 `L4`・範囲 `M4`・コマ・面・腕C は L39 のまま(写すだけ)。

IC1: 頁ごとに `F_new ⊆ F_old`(原寸と 1/4 尺の両方)/ 抜けた層が 0 の頁は `F4` がバイト一致。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l42_prepare_20261130.py
"""
import collections
import json
import os
import pickle
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l39_prepare_20261108 as P39                                   # noqa: E402
import l40_picture_only_floor_20261129 as L40                       # noqa: E402

ROOT = P39.ROOT
OLD = P39.CACHE
NEW = f'{ROOT}/results/l42_cache'


def main():
    os.makedirs(NEW, exist_ok=True)
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    cut = collections.Counter()
    js = P39.drop_wip(P39.jobs(zz, fill, line), cut)
    why_n = collections.Counter()
    bad = 0
    for i, job in enumerate(js, 1):
        pid, work, fz, lz, sel = job
        old = pickle.load(open(f'{OLD}/{pid}.pkl', 'rb'))
        lm, shape = P39.layer_masks(fz, 'solid', collections.Counter())
        assert tuple(shape) == tuple(old['shape']), pid
        Fo = np.zeros(shape, bool)
        Fn = np.zeros(shape, bool)
        dropped = 0
        for lid, m in lm:
            Fo |= m
            why, _ = L40.classify(pid, lid)
            if why.startswith('R1') or why.startswith('R2'):
                why_n[(work, why)] += 1
                dropped += 1
            else:
                Fn |= m
        F4o = P39.down(Fo, old['F4'].shape, True)
        same_old = np.array_equal(F4o, old['F4'])           # 作り直した旧の標的が L39 と一致するか
        F4n = P39.down(Fn, old['F4'].shape, True)
        sub = not (Fn & ~Fo).any() and not (F4n.astype(bool) & ~old['F4'].astype(bool)).any()
        eq = (dropped > 0) or np.array_equal(F4n, old['F4'])
        ok = same_old and sub and eq
        bad += not ok
        new = dict(old)
        new['F4'] = F4n
        pans = []
        for pan in old['panels']:
            y0, y1, x0, x1 = pan['box']
            Pm = P39.unpack(pan['P'])
            q = dict(pan)
            q['oracle'] = P39.pack(Fn[y0:y1, x0:x1] & Pm)
            pans.append(q)
        new['panels'] = pans
        new['n_fill_layers_dropped'] = dropped
        pickle.dump(new, open(f'{NEW}/{pid}.pkl', 'wb'), protocol=4)
        print(f'  {i}/{len(js)} {pid}  塗りの層 {len(lm)} / 抜いた {dropped}  '
              f'標的の画素 {int(Fo.sum()):,} -> {int(Fn.sum()):,}'
              f'  IC1 {"ok" if ok else "**NG** (旧の再現 %s / 部分集合 %s / 一致 %s)" % (same_old, sub, eq)}',
              flush=True)
    shutil.copy(f'{OLD}/_index.json', f'{NEW}/_index.json')
    print('\n抜いた塗りの層(理由別):')
    for k, v in sorted(why_n.items()):
        print(f'  {k[0]}  {k[1]}  {v}')
    print(f'\n**IC1 材料 -> {"PASS" if bad == 0 else f"FAIL({bad} 頁)"}**')
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
