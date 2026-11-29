# -*- coding: utf-8 -*-
"""L40: 床の集まりと面プールを「絵の面」に絞り、床を引き直す(登録 `doc/l40_picture_only_floor_registration_20261129.md`)。

規則(上から順、最初に当たった理由で1回だけ):
  R1 範囲の外 —— 単位の層の道(層 + 祖先の名前)に `effect`(ユーザー 11-29。範囲の裁定)
  R2 描き文字(推測)—— census の推測の列 `rule == N` で値 1(単位の層かその祖先)
  残す —— `モザイク` を道に含む数は別に印字
単位の層: 面は `top_lid`(面と重なりが最大の塗り層)、片は `piece_lid`。

床の推定は 11-07 の器具 `l38_fragment_floor_20261107.py` と同じ統計・同じ種(Random(7))。
**床は決めない**(作者が決める。規律6)。

    /home/sh1/deepl/lineart/venv/bin/python tools/evaluation/l40_picture_only_floor_20261129.py
"""
import collections
import csv
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l38_floor_collection_20261110 as FC                          # noqa: E402
import l38_fragment_floor_20261107 as F7                            # noqa: E402

ROOT = '/home/sh1/deepl/lineart-fill-region'
ZCSV = f'{ROOT}/inbox/layer_z_order_priority65.csv'
GUESS = f'{ROOT}/data/census/kakimoji_guess_20261129/kakimoji_guess_20261125.csv'
CHECK = f'{ROOT}/data/census/kakimoji_guess_20261129/kakimoji_guess_n_check_20261129.csv'
PRE = f'{ROOT}/results/l38_merge_cause_20261106.json'
SEP = f'{ROOT}/results/l38_faces_separated_20261108.json'
OUT = f'{ROOT}/results/l40_picture_only_floor_20261129.json'
FLOOR_OLD = 6000

# ------------------------------------------------------------------ 層の道と規則
LAY, PPATH = {}, {}
for r in csv.DictReader(open(ZCSV, encoding='utf-8-sig')):
    LAY[(r['page_id'], r['layer_id'])] = r
    PPATH[r['page_id']] = r['page_path']
NGUESS = {}
for r in csv.DictReader(open(GUESS, encoding='utf-8-sig')):
    if r['rule'].startswith('N'):
        NGUESS[(r['page_path'], r['layer_id'])] = r['kakimoji_guess']


def chain(pid, lid):
    out, k = [], (pid, str(lid))
    while k in LAY:
        out.append(k)
        p = LAY[k]['parent_id']
        if not p:
            break
        k = (pid, p)
    return out


def classify(pid, lid, names_only=False):
    """-> (理由, モザイクか)。names_only=True は IC1 の名前だけの形。"""
    ch = chain(pid, lid)
    if not ch:
        return '層が表に無い', False
    names = [LAY[k]['name'] for k in ch]
    mosaic = any('モザイク' in n for n in names)
    if any('effect' in n.lower() for n in names):
        return 'R1 範囲の外(effect)', mosaic
    if names_only:
        if any('描き文字' in n for n in names):
            return 'R2 描き文字', mosaic
    elif any(NGUESS.get((PPATH[pid], k[1])) == '1' for k in ch):
        return 'R2 描き文字(推測 N)', mosaic
    return '残す', mosaic


def classify_ic1(pid, lid):
    """11-11 の診断の形(最上層の道の名前に `effect` / `描き文字` を含むか、独立に)。"""
    names = [LAY[k]['name'] for k in chain(pid, lid)]
    return any('effect' in n for n in names), any('描き文字' in n for n in names)


PRE_IDX = {(r['work'], r['pid'], r['comp'], r['region'], r['area']): r
           for r in json.load(open(PRE, encoding='utf-8'))}


def unit_layer(key):
    if key[0] == 'face':
        r = PRE_IDX.get(tuple(key[1:]))
        return (r['work'], r['pid'], r['top_lid']) if r else None
    parent, lid = key[1], key[2]
    return (parent[0], parent[1], lid)


# ------------------------------------------------------------------ 推定器(11-07 と同じ手順・同じ種)
def estimate(rows):
    """rows = [(面積, 答えられなかったか)]。-> dict。乱数の使い方は 11-07 の器具の順のまま。"""
    A = np.array([r[0] for r in rows])
    U = np.array([r[1] for r in rows])
    best = F7.youden(A, U)
    if not best:
        return None
    rnd = random.Random(7)
    obs, hitn = best[0][0], 0
    for _ in range(2000):
        s = U.copy()
        rnd.shuffle(s)
        b = F7.youden(A, s)
        hitn += bool(b) and b[0][0] >= obs
    bs = []
    n = len(rows)
    for _ in range(400):
        ix = [rnd.randrange(n) for _ in range(n)]
        b = F7.youden(A[ix], U[ix])
        if b:
            bs.append(b[0][1])
    bs.sort()
    bands = []
    for lo, hi in F7.BANDS:
        g = [r for r in rows if lo <= r[0] < hi]
        if g:
            bands.append((lo, hi, len(g), sum(1 for r in g if r[1])))
    return dict(n=n, unans=int(U.sum()), J=best[0][0], youden=best[0][1], top3=best[:3],
                p=hitn / 2000, bs_n=len(bs), bs_med=bs[len(bs) // 2],
                bs_lo=bs[int(.05 * len(bs))], bs_hi=bs[int(.95 * len(bs))], bands=bands)


def show(name, e):
    if e is None:
        print(f'  {name}: 推定できない(片側が空)')
        return
    print(f'  **{name}**: 単位 {e["n"]} / 答えられなかった {e["unans"]} ({e["unans"] / e["n"]:.1%})'
          f' / Youden 最良 **{e["youden"]:,}**(J={e["J"]:.3f})/ 並べ替え **p={e["p"]:.3f}**'
          f' / ブートストラップ {e["bs_n"]} 回 中央 **{e["bs_med"]:,}**(5% {e["bs_lo"]:,} / 95% {e["bs_hi"]:,})')
    for lo, hi, g, k in e['bands']:
        print(f'      {lo:>8,} 〜 {hi if hi < 10 ** 12 else "":>9}  単位 {g:>4}  答えられず {k:>3}({k / g:>5.1%})')


def rows_1107():
    """11-07 の器具と同じ集まり(IC2)。器具の本体と同じ結び方。"""
    idx = collections.defaultdict(list)
    for r in json.load(open(F7.CAUSE, encoding='utf-8')):
        idx[(r['work'], r['pid'], r['comp'], r['region'])].append(r)
    data = {}
    for ln in open(F7.FW, encoding='utf-8'):
        if not ln.strip():
            continue
        r = json.loads(ln)
        h = idx.get((r['work'], r['pid'], r['comp'], r['region']), [])
        if len(h) != 1:
            continue
        f = h[0]
        data[(f['work'], f['pid'], f['comp'], f['region'], f['area'])] = (f['area'], r['choice'] == 'skip')
    for d, af in F7.IVS:
        km = json.loads((F7.ROOT / d / 'map.json').read_text(encoding='utf-8'))
        for ln in open(F7.ROOT / d / af, encoding='utf-8'):
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = km[r['item_id']]
            data[(m['work'], m['pid'], m['comp'], m['region'], m['area'])] = (
                m['area'], r['value'] in ('__unknown__', '__none__'))
    return list(data.values())


def main():
    out = {}
    # ---------------- IC3
    chk = list(csv.DictReader(open(CHECK, encoding='utf-8-sig')))
    n1 = [r for r in chk if r['n_guess'] == '1']
    agree = sum(1 for r in n1 if NGUESS.get((r['page_path'], r['layer_id'])) == '1')
    print(f'IC3: 確かめの表で N 1 の層 {len(n1)}(期待 18)、列の中でも 1 {agree}'
          f' -> **{"一致" if len(n1) == agree == 18 else "外れ —— 止める"}**')
    if not len(n1) == agree == 18:
        sys.exit(1)
    # ---------------- IC2
    e7 = estimate(rows_1107())
    ok2 = (e7['bs_med'], e7['youden'], round(e7['p'], 3)) == (5868, 8212, 0.004)
    print(f'IC2: 11-07 の集まり {e7["n"]} 単位 -> 中央 {e7["bs_med"]:,} / Youden {e7["youden"]:,} / p={e7["p"]:.3f}'
          f'  期待 5,868 / 8,212 / 0.004 -> **{"一致" if ok2 else "外れ —— 止める"}**')
    if not ok2:
        sys.exit(1)

    # ---------------- 床の集まり
    units, _ = FC.collect()
    ic1 = collections.Counter()
    by = collections.defaultdict(list)          # (work, 理由) -> [(面積, 答えられず)]
    mos = collections.Counter()
    nolayer = collections.Counter()
    for k, u in units.items():
        ul = unit_layer(k)
        if ul is None:
            nolayer['面の鍵が分ける前の表に無い'] += 1
            continue
        w, pid, lid = ul
        e, kk = classify_ic1(pid, lid)
        ic1['effect'] += e
        ic1['描き文字'] += kk
        why, m = classify(pid, lid)
        by[(w, why)].append((u['area'], not u['answered']))
        if m and why == '残す':
            mos[w] += 1
    ok1 = (ic1['effect'], ic1['描き文字']) == (64, 83)
    print(f'IC1(床の集まり): effect {ic1["effect"]} / 描き文字 {ic1["描き文字"]}  期待 64 / 83'
          f' -> **{"一致" if ok1 else "外れ"}**')
    print(f'\n=== 床の集まり: 前 {len(units)} 単位(11-10)===')
    for k, v in nolayer.items():
        print(f'  層に結べない {v}  {k}')
    for w in ('ako6', 'ako7'):
        tot = sum(len(v) for (ww, _), v in by.items() if ww == w)
        print(f'  {w}: 前 {tot}')
        for (ww, why), v in sorted(by.items()):
            if ww == w:
                print(f'      {why:<22} {len(v):>4}')
        print(f'      うち残す側で道に モザイク {mos[w]}')
    kept = {w: by[(w, '残す')] for w in ('ako6', 'ako7')}
    print(f'  **後(残す)**: ako6 {len(kept["ako6"])} / ako7 {len(kept["ako7"])} / 計 {sum(map(len, kept.values()))}')

    # ---------------- 面プール 656 / 小片 551
    sep = json.load(open(SEP, encoding='utf-8'))
    pre = json.load(open(PRE, encoding='utf-8'))
    small = [r for r in pre if r['area'] < FLOOR_OLD]
    for name, rows, lidf in (('面プール', sep, lambda r: r['piece_lid'] if r['origin'] == 'piece' else r['top_lid']),
                             ('小片プール(層に結べる分)', small, lambda r: r['top_lid'])):
        c = collections.Counter()
        ic = collections.Counter()
        for r in rows:
            why, m = classify(r['pid'], lidf(r))
            c[(r['work'], why)] += 1
            if m and why == '残す':
                c[(r['work'], '  (残す側で道に モザイク)')] += 1
            e, kk = classify_ic1(r['pid'], lidf(r))
            ic['effect'] += e
            ic['描き文字'] += kk
        print(f'\n=== {name}: 前 {len(rows)} ===')
        if name == '面プール':
            ok = (ic['effect'], ic['描き文字']) == (114, 109)
            print(f'  IC1: effect {ic["effect"]} / 描き文字 {ic["描き文字"]}  期待 114 / 109 -> **{"一致" if ok else "外れ"}**')
        for k, v in sorted(c.items()):
            print(f'  {k[0]}  {k[1]:<24} {v:>4}')
        out[name] = {f'{a}|{b}': v for (a, b), v in c.items()}
    print('  小片プールの残り 116(床の下の片 + どの片にも入らない画素)は判定できない(ファイルに無い。追補1)')

    # ---------------- 片の親の面(診断)
    fam = collections.defaultdict(collections.Counter)
    for r in sep:
        if r['origin'] == 'piece':
            fam[tuple(r['parent'])][classify(r['pid'], r['piece_lid'])[0]] += 1
    mixed = sum(1 for v in fam.values() if len(v) > 1)
    print(f'\n診断: 割った親の面 {len(fam)} のうち、片の理由が混ざる面 {mixed}')

    # ---------------- 床の推定
    print('\n=== 床の推定(11-07 と同じ手。**床は決めない**)===')
    print(f'  前: 床 {FLOOR_OLD:,}(11-07、併せた集まり 302 単位、中央 5,868 / Youden 8,212 / p=0.004)')
    for w in ('ako6', 'ako7'):
        e = estimate(kept[w])
        show(f'後 {w}', e)
        out[f'est_{w}'] = {k: v for k, v in (e or {}).items() if k != 'top3'}
    e = estimate(kept['ako6'] + kept['ako7'])
    show('後 併せた形(11-07 と比べるためだけ。1つの数として引用しない)', e)
    out['est_pooled'] = {k: v for k, v in (e or {}).items() if k != 'top3'}
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n書いた: {OUT}')


if __name__ == '__main__':
    main()
