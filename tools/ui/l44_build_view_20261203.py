# -*- coding: utf-8 -*-
"""L44 を絵全体で見る画面の問い(目視。採点ではない)。登録 `doc/l44_panel_size_registration_20261202.md`
「作ったら作者・ユーザーに出す画面(12-02 の画面 :8793 と同じ形)を、結果の後に 20 コマで作る(残したコマから無作為)」。

コマ 20(作品ごと 10。残したコマのうち標準の面の在るコマから `default_rng(20261204)`。種は 20261108)。1コマに絵 8 枚:
 1 作者の塗り / 2 L43 の予測 / 3 腕 A の予測 / 4 腕 B の予測(原寸、赤。緑の輪郭 = 当てた面 / 青の輪郭 = 外した面)
 5・6 腕 A が見た絵(長辺 768 に合わせた。L43 と同じ見え方)と「塗る」の強さ
 7・8 腕 B が見た絵(全部のコマで同じ倍率 s に縮めた)と「塗る」の強さ
出力 `data/l44_view_20261203/`(追跡しない)。

    /home/sh1/deepl/lineart/venv/bin/python tools/ui/l44_build_view_20261203.py
    /home/sh1/deepl/lineart/venv/bin/python tools/ui/interview_server.py data/l44_view_20261203/questions.json --lan --port 8794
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
sys.path.insert(0, f'{ROOT}/tools/ui')
import l39_prepare_20261108 as P39                                   # noqa: E402
import l39_score_20261108 as S                                       # noqa: E402
import l41_rescore_20261130 as L41                                   # noqa: E402
import l43_score_20261201 as SC                                      # noqa: E402
import l43_panel_20261201 as T                                       # noqa: E402
import l43_view_20261202 as V                                        # noqa: E402
import l44_select_20261202 as SEL                                    # noqa: E402
from l43_build_view_20261202 import seen, conf                       # noqa: E402
from l39_prepare_20261108 import unpack                              # noqa: E402

OUT = f'{ROOT}/data/l44_view_20261203'
SEED = '20261108'
N_PER_WORK = 10


def main():
    os.makedirs(f'{OUT}/img', exist_ok=True)
    idx, cat, _, _ = L41.categories()
    kept, _, _, s, _ = SEL.keep()
    zz = P39.zmap()
    fill, line = P39.arms('gated')
    jobs = {j[0]: j for j in P39.drop_wip(P39.jobs(zz, fill, line), collections.Counter())}
    rng = np.random.default_rng(20261204)
    items = []
    for work in ('ako6', 'ako7'):
        pages = S.load_test(work)
        tps = [pickle.load(open(f'{T.PAN}/{pg["pid"]}.pkl', 'rb')) for pg in pages]
        runs = {'L43': f'{ROOT}/results/l43_runs/test_{work}_seed{SEED}',
                'A': f'{ROOT}/results/l44_runs/A_test_{work}_seed{SEED}',
                'B': f'{ROOT}/results/l44_runs/B_test_{work}_seed{SEED}'}
        cand = [(pi, k) for pi, pg in enumerate(pages) for k, pan in enumerate(pg['panels'])
                if (pg['pid'], k) in kept and any(cat[i] == 'std' for i, _ in pan['faces'])]
        print(f'{work}: 候補(残したコマで標準の面の在るコマ){len(cand)}', flush=True)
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
            preds, hits = {}, {}
            for nm, run in runs.items():
                pm = SC.panel_probs(run, pg, tp, 'l43')[k] & P
                big, _ = S.comps_ge(pm)
                hits[nm], _ = S.match(big, std, S.MAIN)
                preds[nm] = pm
            imgs = {'author': V.pane(Lc, [(m, (60, 110, 230), .45) for m in std]
                                     + [(m, (150, 150, 150), .45) for m in oth] + [(outP, (225, 225, 225), 1.0)], [])}
            for nm in runs:
                imgs[nm] = V.pane(Lc, [(preds[nm], (230, 40, 40), .45), (outP, (225, 225, 225), 1.0)],
                                  [(m, (0, 170, 0) if j in hits[nm] else (60, 110, 230)) for j, m in enumerate(std)])
            X = tpan['X']
            # 腕 A が見た絵(L43 と同じ長辺 768)
            crA = cv2.imread(f'{runs["A"]}/prob/{pg["pid"]}__k{tpan["k"]}.png', 0).astype(np.float32)
            nh, nw = T.fit_size(*X.shape)
            inA = np.clip(T.fit(X, 'x'), 0, 255).astype(np.uint8)[:nh, :nw]
            prA = np.clip(T.fit(crA, 'x'), 0, 255).astype(np.uint8)[:nh, :nw]
            # 腕 B が見た絵(倍率 s)
            crB = cv2.imread(f'{runs["B"]}/prob/{pg["pid"]}__k{tpan["k"]}.png', 0).astype(np.float32)
            bh, bw = SEL.scale_size(*X.shape, s)
            inB = np.clip(SEL.sfit(X, 'x', s), 0, 255).astype(np.uint8)[:bh, :bw]
            prB = np.clip(SEL.sfit(crB, 'x', s), 0, 255).astype(np.uint8)[:bh, :bw]
            iid = f'{work}_{pg["pid"][-8:]}_k{k}'
            names = {}
            for tag, im in imgs.items():
                names[tag] = f'img/{iid}_{tag}.png'
                cv2.imwrite(f'{OUT}/{names[tag]}', cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            for tag, im in (('seeA', seen(inA)), ('confA', conf(inA, prA)), ('seeB', seen(inB)), ('confB', conf(inB, prB))):
                names[tag] = f'img/{iid}_{tag}.png'
                cv2.imwrite(f'{OUT}/{names[tag]}', im)
            ns = len(std)
            h4 = ' '.join(f'{nm} {len(hits[nm])}' for nm in runs)
            items.append(dict(
                id=iid, version='l44',
                note=(f'{work} {pg["pid"][-8:]} コマ{k} / 標準の面 {ns}・外した面 {len(oth)} / 当てた面 {h4} / '
                      f'1/4 尺のコマ {X.shape[1]}×{X.shape[0]} → 腕 A {nw}×{nh} / 腕 B {bw}×{bh}'),
                images=[
                    dict(src=names['author'], caption='作者の塗り(青 = 採点する面 / 灰 = 外した面)', target=True),
                    dict(src=names['L43'], caption=f'L43 の予測(赤。全部のコマで学習)。緑の輪郭 = 当てた面 {len(hits["L43"])}/{ns}'),
                    dict(src=names['A'], caption=f'腕 A の予測(極端なコマ・入れ子を外して学習)。当てた面 {len(hits["A"])}/{ns}'),
                    dict(src=names['B'], caption=f'腕 B の予測(外したうえで全部同じ倍率)。当てた面 {len(hits["B"])}/{ns}'),
                    dict(src=names['seeA'], caption=f'腕 A が見た絵({nw}×{nh}。コマごとに倍率が違う。コマの外は消してある)'),
                    dict(src=names['confA'], caption='腕 A が「塗る」と見た強さ(赤が濃いほど強い)'),
                    dict(src=names['seeB'], caption=f'腕 B が見た絵({bw}×{bh}。どのコマも同じ倍率 {s:.3f})'),
                    dict(src=names['confB'], caption='腕 B が「塗る」と見た強さ(赤が濃いほど強い)'),
                ]))
            print(f'  {iid}  標準 {ns}  {h4}', flush=True)
    spec = dict(
        interview_id='l44_view_20261203',
        question='この絵で気づいたことはありますか?(見るための画面です。あれば一言の欄に)',
        unit='コマ',
        decides='線から塗りの面を学ぶこの道を続けるか・何を変えるかの手がかりにする',
        choices=[dict(value='crop', label='見た絵がおかしい', help='腕 A・B が見た絵の形・大きさ'),
                 dict(value='face', label='正解の面がおかしい', help='青の面'),
                 dict(value='pred', label='予測がおかしい', help='赤・強さ'),
                 dict(value='ok', label='特になし')],
        items=items)
    json.dump(spec, open(f'{OUT}/questions.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'書いた: {OUT}/questions.json({len(items)} コマ)')


if __name__ == '__main__':
    main()
