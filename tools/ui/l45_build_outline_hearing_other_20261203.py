# -*- coding: utf-8 -*-
"""聞き取り(他の作品 20 頁): この塗りは線で囲われた面の塗りか陰影か。:8795 v2 と同じ問い。
support(縁を線が支える割合)が作者の分類を再現するかを、ako6・ako7 と別の頁で確かめる(規律13)。**support は画面に出さない**。

面 20: `results/l45_faces_other_works_20261203.json` から、support の帯 [0,.3)[.3,.6)[.6,.85)[.85,1] ごとに 5 面
(`default_rng(20261208)`。帯の中は作品を順に回して選ぶ)。絵 2 枚: 線の層だけ / 線の層 + この面(青)。原寸。
出力 `data/l45_outline_other_20261203/`(追跡しない)。

    /home/sh1/deepl/lineart/venv/bin/python tools/ui/l45_build_outline_hearing_other_20261203.py
    /home/sh1/deepl/lineart/venv/bin/python tools/ui/interview_server.py data/l45_outline_other_20261203/questions.json --lan --port 8796
"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = '/home/sh1/deepl/lineart-fill-region'
sys.path.insert(0, f'{ROOT}/tools/evaluation')
import l45_faces_other_works_20261203 as FW                          # noqa: E402

OUT = f'{ROOT}/data/l45_outline_other_20261203'
BANDS = [(0, .3), (.3, .6), (.6, .85), (.85, 1.01)]
WORKS = ('gal', 'ako5', 'succor', 'akocult')
MARGIN = 150


def main():
    os.makedirs(f'{OUT}/img', exist_ok=True)
    faces = json.load(open(FW.OUT, encoding='utf-8'))
    rng = np.random.default_rng(20261208)
    pick = []
    for lo, hi in BANDS:
        c = [f for f in faces if lo <= f['support'] < hi]
        byw = {w: [f for f in c if f['work'] == w] for w in WORKS}
        print(f'帯 [{lo}, {hi}) 候補 {len(c)}  ' + ' / '.join(f'{w} {len(v)}' for w, v in byw.items()))
        got, wi = [], 0
        while len(got) < 5:
            w = WORKS[wi % len(WORKS)]
            wi += 1
            rest = [f for f in byw[w] if f not in got]
            if rest:
                got.append(rest[rng.integers(len(rest))])
        pick += got
    order = rng.permutation(len(pick))
    rows, _ = FW.page_meta()
    cache, items, key = {}, [], []
    for n, j in enumerate(order):
        f = pick[j]
        if f['pid'] not in cache:
            cache.clear()
            cache[f['pid']] = FW.load_page(f['pid'], rows)
        L, koma, fills, _ = cache[f['pid']]
        F = FW.face_mask(L, koma, fills, f)
        y0, y1, x0, x1 = f['box']
        Lc = L[y0:y1, x0:x1]
        ys, xs = np.where(F)
        a0, a1 = max(0, ys.min() - MARGIN), min(F.shape[0], ys.max() + MARGIN)
        b0, b1 = max(0, xs.min() - MARGIN), min(F.shape[1], xs.max() + MARGIN)
        only = np.full(F.shape + (3,), 255, np.uint8)
        only[~koma[f['koma']][y0:y1, x0:x1]] = 225
        only[Lc] = 0
        both = only.copy()
        both[F] = (230, 170, 120)
        both[Lc] = 0
        iid = f'{n + 1:02d}_{f["work"]}_{f["pid"]}_L{f["layer"]}_c{f["comp"]}'
        for tag, im in (('line', only), ('fill', both)):
            cv2.imwrite(f'{OUT}/img/{iid}_{tag}.png', im[a0:a1, b0:b1])
        items.append(dict(id=iid, version='v2', note=f'{f["work"]} {f["year"]} {f["pid"]} / 層 {f["layer"]}({f["kind"]})',
                          images=[dict(src=f'img/{iid}_line.png', caption='線の層だけ(黒。淡い灰 = コマの外)'),
                                  dict(src=f'img/{iid}_fill.png', caption=f'線の層 + この塗りの面(青。{f["kind"]})', target=True)]))
        key.append(dict(id=iid, **{k: f[k] for k in ('work', 'kind', 'support', 'in_line', 'leak', 'area')}))
        print(iid, flush=True)
    spec = dict(
        interview_id='l45_outline_other_20261203',
        question='この塗り(青)は、線で囲われた面を塗ったものですか、陰影を表したものですか?',
        unit='青の塗りの面1つ',
        decides='「線で囲われた面の塗り」(検討の対象)と「陰影」(対象外)を機械で見分ける列が、ako6・ako7 の外の作品でもあなたの分類を再現するか',
        choices=[dict(value='enclosed', label='線で囲われた面の塗り', help='対象'),
                 dict(value='shade', label='陰影', help='対象外。艶抜きの髪も陰影'),
                 dict(value='mixed', label='混ざっている', help='一部は囲われた面、一部は陰影')],
        items=items)
    json.dump(spec, open(f'{OUT}/questions.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump(key, open(f'{ROOT}/results/l45_outline_other_key_20261203.json', 'w'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}/questions.json({len(items)} 面)')


if __name__ == '__main__':
    main()
