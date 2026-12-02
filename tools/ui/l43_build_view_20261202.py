# -*- coding: utf-8 -*-
"""L42 と L43 を絵全体で見る画面の問い(目視。採点ではない)。ユーザー 12-02「２０枚程度、絵全体をみたい　今度はUIを通して」。

コマ 20(作品ごと 10。標準の面の在るコマから `default_rng(20261203)`。種は 20261108)。1コマに絵 5 枚:
 1 作者の塗り(原寸の線 + 青 = 標準の面 / 灰 = 外した面 / 淡い灰 = コマの外)
 2 L42 の予測(原寸、赤。緑の輪郭 = 当てた面 / 青の輪郭 = 外した面)
 3 L43 の予測(同じ)
 4 L42 が見た絵: 1/4 尺の入力(コマの外接矩形)と確率の濃淡(黒 = 1)を横に
 5 L43 が見た絵: 768 の入力(コマの外は消えている)と確率の濃淡を横に
出力 `data/l43_view_20261202/`(追跡しない)。

    /home/sh1/deepl/lineart/venv/bin/python tools/ui/l43_build_view_20261202.py
    /home/sh1/deepl/lineart/venv/bin/python tools/ui/interview_server.py data/l43_view_20261202/questions.json --lan --port 8793
"""
import collections
import json
import os
import pickle
import sys

import cv2
import numpy as np

ROOT = '/home/sh1/deepl/lineart-fill-region'
sys.path.insert(0, f'{ROOT}/tools/evaluation')
import l39_prepare_20261108 as P39                                   # noqa: E402
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_score_20261201 as SC                                      # noqa: E402
import l43_panel_20261201 as T                                       # noqa: E402
import l43_view_20261202 as V                                        # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

OUT = f'{ROOT}/data/l43_view_20261202'
SEED = '20261108'
N_PER_WORK = 10


def seen(x_u8):
    """モデルが見た絵(墨 = 黒)。"""
    return cv2.cvtColor(255 - x_u8, cv2.COLOR_GRAY2BGR)


def conf(x_u8, prob_u8):
    """見た絵を淡くし、その上に「塗る」の確からしさを赤の濃さで重ねる(0 = 透明、1 = 濃い赤)。"""
    base = (255 - x_u8.astype(np.float32) * 0.35)[..., None].repeat(3, 2)   # 線は淡い灰
    a = (prob_u8.astype(np.float32) / 255)[..., None]
    red = np.array([40, 40, 230], np.float32)                                # BGR
    return np.clip(base * (1 - a) + red * a, 0, 255).astype(np.uint8)


def main():
    os.makedirs(f'{OUT}/img', exist_ok=True)
    idx, cat, _, _ = L41.categories()
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    jobs = {j[0]: j for j in P39.drop_wip(P39.jobs(zz, fill, line), collections.Counter())}
    rng = np.random.default_rng(20261203)
    items = []
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        tps = [pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl', 'rb')) for pg in pages]
        r42 = f'{ROOT}/results/l42_runs/test_{work}_seed{SEED}'
        r43 = f'{ROOT}/results/l43_runs/test_{work}_seed{SEED}'
        cand = [(pi, k) for pi, pg in enumerate(pages) for k, pan in enumerate(pg['panels'])
                if any(cat[i] == 'std' for i, _ in pan['faces'])]
        pick = sorted(rng.choice(len(cand), N_PER_WORK, replace=False).tolist())
        for c in pick:
            pi, k = cand[c]
            pg, tp = pages[pi], tps[pi]
            pan, tpan = pg['panels'][k], tp['panels'][k]
            y0, y1, x0, x1 = pan['box']
            P = unpack(pan['P'])
            std = [unpack(t) for i, t in pan['faces'] if cat[i] == 'std']
            oth = [unpack(t) for i, t in pan['faces'] if cat[i] != 'std']
            Lc = V.line_full(jobs[pg['pid']], tuple(pg['shape']))[y0:y1, x0:x1]
            outP = ~P
            p42 = SC.panel_probs(r42, pg, tp, 'l42ic')[k] & P
            p43 = SC.panel_probs(r43, pg, tp, 'l43')[k] & P
            hits = {}
            for nm, pm in (('L42', p42), ('L43', p43)):
                big, _ = S.comps_ge(pm)
                hits[nm], _ = S.match(big, std, S.MAIN)
            A = V.pane(Lc, [(m, (60, 110, 230), .45) for m in std] + [(m, (150, 150, 150), .45) for m in oth]
                       + [(outP, (225, 225, 225), 1.0)], [])
            B = {nm: V.pane(Lc, [(pm, (230, 40, 40), .45), (outP, (225, 225, 225), 1.0)],
                            [(m, (0, 170, 0) if j in hits[nm] else (60, 110, 230)) for j, m in enumerate(std)])
                 for nm, pm in (('L42', p42), ('L43', p43))}
            # 見た絵と確率
            a0, a1, b0, b1 = tpan['c4']
            page42 = cv2.imread(f'{r42}/prob/{pg["pid"]}.png', cv2.IMREAD_GRAYSCALE)
            in42 = pg['L4'][a0:a1, b0:b1]
            see42, conf42 = seen(in42), conf(in42, page42[a0:a1, b0:b1])
            crop43 = cv2.imread(f'{r43}/prob/{pg["pid"]}__k{tpan["k"]}.png', cv2.IMREAD_GRAYSCALE)
            in768 = np.clip(T.fit(tpan['X'], 'x'), 0, 255).astype(np.uint8)
            pr768 = np.clip(T.fit(crop43.astype(np.float32), 'x'), 0, 255).astype(np.uint8)
            nh, nw = T.fit_size(*tpan['X'].shape)
            see43, conf43 = seen(in768[:nh, :nw]), conf(in768[:nh, :nw], pr768[:nh, :nw])
            iid = f'{work}_{pg["pid"][-8:]}_k{k}'
            names = {}
            for tag, im in (('author', A), ('l42', B['L42']), ('l43', B['L43'])):
                names[tag] = f'img/{iid}_{tag}.png'
                cv2.imwrite(f'{OUT}/{names[tag]}', cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            for tag, im in (('see42', see42), ('conf42', conf42), ('see43', see43), ('conf43', conf43)):
                names[tag] = f'img/{iid}_{tag}.png'
                cv2.imwrite(f'{OUT}/{names[tag]}', im)
            ns = len(std)
            sc = tpan['X'].shape
            items.append(dict(
                id=iid, version='v2',
                note=(f'{work} {pg["pid"][-8:]} コマ{k} / 標準の面 {ns}・外した面 {len(oth)} / '
                      f'当てた面 L42 {len(hits["L42"])}・L43 {len(hits["L43"])} / '
                      f'1/4 尺のコマ {sc[1]}×{sc[0]} → L43 は {nw}×{nh} に{"拡大" if max(sc) < T.SIDE else "縮小"}'),
                images=[
                    dict(src=names['author'], caption='作者の塗り(青 = 採点する面 / 灰 = 外した面)', target=True),
                    dict(src=names['l42'], caption=f'L42 頁単位の予測(赤)。緑の輪郭 = 当てた面 {len(hits["L42"])}/{ns}'),
                    dict(src=names['l43'], caption=f'L43 コマ単位の予測(赤)。緑の輪郭 = 当てた面 {len(hits["L43"])}/{ns}'),
                    dict(src=names['see42'], caption='L42 が見た絵(1/4 尺。頁から切り出した、コマの外も見えている)'),
                    dict(src=names['conf42'], caption='L42 が「塗る」と見た強さ(赤が濃いほど強い。半分を超えた所が上の赤い予測)'),
                    dict(src=names['see43'], caption=f'L43 が見た絵({nw}×{nh} に合わせた。コマの外は消してある)'),
                    dict(src=names['conf43'], caption='L43 が「塗る」と見た強さ(赤が濃いほど強い。半分を超えた所が上の赤い予測)'),
                ]))
            print(f'  {iid}  標準 {ns}  L42 {len(hits["L42"])}  L43 {len(hits["L43"])}', flush=True)
    spec = dict(
        interview_id='l43_view_20261202',
        question='この絵で気づいたことはありますか?(見るための画面です。あれば一言の欄に)',
        unit='コマ',
        decides='次の登録で何を変えるか(切り出し・正解の面・予測の形)の手がかりにする',
        choices=[dict(value='crop', label='切り出した絵がおかしい', help='L43 が見た絵の形・大きさ'),
                 dict(value='face', label='正解の面がおかしい', help='青の面'),
                 dict(value='pred', label='予測がおかしい', help='赤・確率の濃淡'),
                 dict(value='ok', label='特になし')],
        items=items)
    json.dump(spec, open(f'{OUT}/questions.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}/questions.json({len(items)} コマ)')


if __name__ == '__main__':
    main()
