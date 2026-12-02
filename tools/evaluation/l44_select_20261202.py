# -*- coding: utf-8 -*-
"""L44 の母集団(登録 `doc/l44_panel_size_registration_20261202.md`): 入れ子のコマと極端な大きさのコマを外す。

- 入れ子: コマの島が別のコマの島と重なり、相手より大きい(含む)/ 自分の面積の半分を超えて大きいコマに入る(含まれる)
- 極端な大きさ: 入れ子を除いたコマの「頁に対する面積」の作品ごとの 10% 点未満・90% 点超
- 腕 B の倍率 s = 768 / (残したコマの 1/4 尺の切り出しの長辺の最大、両作品)

`keep()` -> (残したコマの鍵の集合 {(pid, k)}, 理由の表 {(pid, k): 理由}, 10%/90% 点, s)

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l44_select_20261202.py   # IC2 を印字
"""
import collections
import glob
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l43_panel_20261201 as T                                       # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

SRC = f'{T.ROOT}/results/l42_cache'
EXPECT_NEST = 7


def _panels():
    rows = []
    for f in sorted(glob.glob(f'{SRC}/[0-9]*.pkl')):
        d = pickle.load(open(f, 'rb'))
        tp = pickle.load(open(f'{T.PAN}/{d["pid"]}.pkl', 'rb'))
        H, W = d['shape']
        Ps = []
        for pan in d['panels']:
            y0, y1, x0, x1 = pan['box']
            Pf = np.zeros((H // 4 + 1, W // 4 + 1), bool)
            m = unpack(pan['P'])[::4, ::4]
            Pf[y0 // 4:y0 // 4 + m.shape[0], x0 // 4:x0 // 4 + m.shape[1]] = m
            Ps.append(Pf)
        for i, pan in enumerate(d['panels']):
            P, a = Ps[i], Ps[i].sum()
            cont = any((P & Q).any() and Q.sum() < a for j, Q in enumerate(Ps) if j != i)
            inside = any((P & Q).sum() > 0.5 * a and Q.sum() > a for j, Q in enumerate(Ps) if j != i)
            rows.append(dict(work=d['work'], pid=d['pid'], k=i, area=a * 16 / (H * W), nest=cont or inside,
                             long4=max(tp['panels'][i]['X'].shape), has_face=bool(pan['faces'])))
    return rows


def keep():
    rows = _panels()
    why, cut = {}, {}
    for w in ('ako6', 'ako7'):
        r = [x for x in rows if x['work'] == w]
        A = np.array([x['area'] for x in r if not x['nest']])
        lo, hi = np.percentile(A, [10, 90])
        cut[w] = (float(lo), float(hi))
        for x in r:
            key = (x['pid'], x['k'])
            if x['nest']:
                why[key] = '入れ子'
            elif x['area'] < lo:
                why[key] = '小さい(10% 点未満)'
            elif x['area'] > hi:
                why[key] = '大きい(90% 点超)'
            else:
                why[key] = '残す'
    kept = {k for k, v in why.items() if v == '残す'}
    long_max = max(x['long4'] for x in rows if (x['pid'], x['k']) in kept)
    s = T.SIDE / long_max
    return kept, why, cut, s, rows


def scale_size(h, w, s):
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def sfit(a, kind, s):
    """腕 B: 倍率 s で縮めて 768×768 に左上詰め(はみ出しは無い —— s は残したコマの最長辺で決めた)。"""
    h, w = a.shape
    nh, nw = scale_size(h, w, s)
    assert nh <= T.SIDE and nw <= T.SIDE, (h, w, s)
    if kind == 'x':
        r = cv2.resize(a.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        r = (cv2.resize(a.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.float32)
    o = np.zeros((T.SIDE, T.SIDE), np.float32)
    o[:nh, :nw] = r
    return o


def sfit_any(a, s):
    """推論だけ: 768 を超えるコマ(外したコマ)も同じ倍率で。キャンバスは 32 の倍数に広げる。"""
    h, w = a.shape
    nh, nw = scale_size(h, w, s)
    Hc, Wc = max(T.SIDE, (nh + 31) // 32 * 32), max(T.SIDE, (nw + 31) // 32 * 32)
    o = np.zeros((Hc, Wc), np.float32)
    o[:nh, :nw] = cv2.resize(a.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    return o


def sunfit(p, h, w, s):
    nh, nw = scale_size(h, w, s)
    return cv2.resize(p[:nh, :nw].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def main():
    kept, why, cut, s, rows = keep()
    n = collections.Counter()
    for x in rows:
        n[(x['work'], why[(x['pid'], x['k'])], 'コマ')] += 1
        n[(x['work'], why[(x['pid'], x['k'])], '面の在るコマ')] += x['has_face']
    for w in ('ako6', 'ako7'):
        print(f'{w}: 頁に対する面積の 10% 点 {cut[w][0]:.4f} / 90% 点 {cut[w][1]:.4f}')
        for r in ('入れ子', '小さい(10% 点未満)', '大きい(90% 点超)', '残す'):
            print(f'  {r:14s} コマ {n[(w, r, "コマ")]:3d}  面の在るコマ {n[(w, r, "面の在るコマ")]:3d}')
    nn = sum(1 for v in why.values() if v == '入れ子')
    print(f'腕 B の倍率 s = 768 / {T.SIDE / s:.0f} = {s:.4f}(1/4 尺に掛ける)')
    print(f'**IC2 入れ子 {nn}(期待 {EXPECT_NEST})-> {"PASS" if nn == EXPECT_NEST else "FAIL"}**')


if __name__ == '__main__':
    main()
