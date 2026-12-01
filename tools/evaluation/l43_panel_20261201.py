# -*- coding: utf-8 -*-
"""L43 のコマの絵(登録 `doc/l43_panel_as_picture_registration_20261201.md`)。材料・IC1・共通の関数。

L42 の材料 `results/l42_cache/<pid>.pkl`(1/4 尺の `L4`・`F4`、原寸のコマ `panels`)から、
コマ成分1つずつを1枚の絵として切り出して `results/l43_panels/<pid>.pkl` に書く。
- 切り出し = コマの外接矩形を 1/4 尺にして四方に 2 画素の余白(頁の端で切る)
- `X` = 入力 `L4` の切り出しで、コマ `P4` の外を 0 / `Y` = 標的 `F4` の切り出し ∩ `P4` / `Mp` = `P4` の切り出し
- `P4` = 原寸の頁の大きさに置いた `P` を `down(…, shape4, True)`(L39 の `M4` と同じ縮め方)
学習・推論の時に長辺 768 へ合わせる(`fit`)。戻すのは `unfit` → `place`(1/4 尺の頁に置く)→ 原寸。

画素の往復: 768 へ合わせて戻した標的と切り出しの `Y` の IoU を印字する(**印字だけ**。登録の追補1 で IC1 は
`l43_ic1_20261201.py` の面の単位の点検に置き換えた。0.98 は測らずに置いた値で、細い塗りの縮小で 24 コマが下回った)。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l43_panel_20261201.py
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
from l39_prepare_20261108 import down, unpack                       # noqa: E402

ROOT = '/home/sh1/deepl/lineart-fill-region'
SRC = f'{ROOT}/results/l42_cache'
PAN = f'{ROOT}/results/l43_panels'
SIDE, MARGIN = 768, 2


def fit_size(h, w):
    s = SIDE / max(h, w)
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def fit(a, kind):
    """切り出し (h, w) -> 768×768(左上詰め)。kind: 'x' 濃度 / 'b' 2値。"""
    h, w = a.shape
    nh, nw = fit_size(h, w)
    if kind == 'x':
        interp = cv2.INTER_AREA if nh < h else cv2.INTER_LINEAR
        r = cv2.resize(a.astype(np.float32), (nw, nh), interpolation=interp)
    else:
        r = (cv2.resize(a.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.float32)
    o = np.zeros((SIDE, SIDE), np.float32)
    o[:nh, :nw] = r
    return o


def unfit(p768, h, w):
    """768×768 の確率(0..1 float)-> 切り出しの大きさ (h, w) の確率(双線形)。"""
    nh, nw = fit_size(h, w)
    return cv2.resize(p768[:nh, :nw].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def place(crop_u8, c4, shape4):
    """切り出しの確率(uint8)を 1/4 尺の頁の大きさの空の画に置く。"""
    a0, a1, b0, b1 = c4
    o = np.zeros(shape4, np.uint8)
    o[a0:a1, b0:b1] = crop_u8
    return o


def to_box(page4_u8, shape, box):
    """1/4 尺の頁の画 -> 原寸(双線形、L39 の prob_full と同じ)-> コマの外接矩形の bool。"""
    y0, y1, x0, x1 = box
    full = cv2.resize(page4_u8, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) >= 128
    return full[y0:y1, x0:x1]


def crop4(box, shape4):
    y0, y1, x0, x1 = box
    H4, W4 = shape4
    return (max(0, y0 // 4 - MARGIN), min(H4, (y1 + 3) // 4 + MARGIN),
            max(0, x0 // 4 - MARGIN), min(W4, (x1 + 3) // 4 + MARGIN))


def load(work_filter):
    """[(page_meta, [panel dict…])]。panel dict: k, box, c4, X, Y, Mp。"""
    out = []
    for p in sorted(glob.glob(f'{PAN}/[0-9]*.pkl')):
        d = pickle.load(open(p, 'rb'))
        if work_filter(d['work']):
            out.append(d)
    return out


def main():
    os.makedirs(PAN, exist_ok=True)
    srcs = sorted(glob.glob(f'{SRC}/[0-9]*.pkl'))
    n = collections.Counter()
    bad = []
    ious = []
    for i, f in enumerate(srcs, 1):
        d = pickle.load(open(f, 'rb'))
        H, W = d['shape']
        shape4 = d['L4'].shape
        pans = []
        for k, pan in enumerate(d['panels']):
            y0, y1, x0, x1 = pan['box']
            Pf = np.zeros((H, W), bool)
            Pf[y0:y1, x0:x1] = unpack(pan['P'])
            P4 = down(Pf, shape4, True).astype(bool)
            c4 = crop4(pan['box'], shape4)
            a0, a1, b0, b1 = c4
            Mp = P4[a0:a1, b0:b1]
            X = np.where(Mp, d['L4'][a0:a1, b0:b1], 0).astype(np.uint8)
            Y = (d['F4'][a0:a1, b0:b1].astype(bool) & Mp)
            # IC1: 768 へ合わせて戻す
            back = unfit(fit(Y, 'b'), *Y.shape) >= 0.5
            u = int((back | Y).sum())
            iou = 1.0 if u == 0 else int((back & Y).sum()) / u
            ious.append(iou)
            if iou < 0.98:
                bad.append((d['pid'], k, iou))
            pans.append(dict(k=k, box=pan['box'], c4=c4, X=X, Y=Y.astype(np.uint8), Mp=Mp.astype(np.uint8),
                             has_face=bool(pan['faces'])))
            n[(d['work'], 'コマ')] += 1
            n[(d['work'], '面の在るコマ')] += bool(pan['faces'])
            n[(d['work'], 'コマ P4 が空(縮めて消えた)')] += int(Mp.sum() == 0)
        pickle.dump(dict(pid=d['pid'], work=d['work'], shape=d['shape'], shape4=shape4, panels=pans),
                    open(f'{PAN}/{d["pid"]}.pkl', 'wb'), protocol=4)
        print(f'  {i}/{len(srcs)} {d["pid"]}  コマ {len(pans)}', flush=True)
    print('\n数:')
    for k, v in sorted(n.items()):
        print(f'  {k[0]}  {k[1]}  {v}')
    print(f'画素の往復 IoU: 最小 {min(ious):.4f} / 中央 {np.median(ious):.4f} / 0.98 未満 {len(bad)}')
    for b in bad:
        print(f'    {b}')
    print('(画素の往復は印字だけ。IC1 は l43_ic1_20261201.py —— 登録 追補1)')


if __name__ == '__main__':
    main()
