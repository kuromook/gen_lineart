# -*- coding: utf-8 -*-
"""L44(L43 の写し。母集団を絞り、腕 B は尺をそろえる。登録 doc/l44_panel_size_registration_20261202.md)L43 腕M: コマを1枚の絵として、線の層 -> 塗りの U-Net を**相手の作品のコマだけで**学習し、試験側のコマの確率を書く。

登録 `doc/l43_panel_as_picture_registration_20261201.md`。網・損失・歩数・最適化・種は L39 §2 のまま
(L42 の器具から写した)。変えたのは単位: 1/4 尺のコマの切り出しを長辺 768 に合わせた絵(`l43_panel_20261201`)。
**最後の歩の重みを使う。** 監視は学習側の先頭 2 頁のコマ(印字だけ)。

    python tools/evaluation/l44_train_20261202.py <腕 A|B> <試験の作品 ako6|ako7> <種> [歩数(煙試験だけ)] [--accum]

出力: `results/l44_runs/<腕>_test_<work>_seed<種>/{final.pth, train.log, prob/<pid>__k<k>.png}`
(確率は 0..255、**1/4 尺のコマの切り出しの大きさ**。重みは追跡しない)
"""
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l43_panel_20261201 as T                                       # noqa: E402
import l44_select_20261202 as SEL                                    # noqa: E402

KEPT, _WHY, _CUT, SCALE, _ = SEL.keep()
ARM = None


def tx(a, kind):
    return T.fit(a, kind) if ARM == 'A' else SEL.sfit(a, kind, SCALE)

ROOT = '/home/sh1/deepl/lineart-fill-region'
STEPS, BATCH, LR, WD = 8000, 8, 1e-3, 1e-4
BASE, DEPTH = 32, 5
N_MONITOR = 2


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                               nn.ReLU(inplace=True),
                               nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                               nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    """素の U-Net。5段の縮小、基底 32(登録 §2)。"""

    def __init__(self, base=BASE, depth=DEPTH):
        super().__init__()
        ch = [min(base * 2 ** k, 512) for k in range(depth + 1)]
        self.inc = Block(1, ch[0])
        self.down = nn.ModuleList(Block(ch[k], ch[k + 1]) for k in range(depth))
        self.up = nn.ModuleList(Block(ch[k + 1] + ch[k], ch[k]) for k in reversed(range(depth)))
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.down:
            skips.append(d(Fn.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for u in self.up:
            s = skips.pop()
            y = Fn.interpolate(y, size=s.shape[-2:], mode='bilinear', align_corners=False)
            y = u(torch.cat([y, s], 1))
        return self.out(y)


def samples(pages, rng, bs):
    """学習側のコマを一様に bs 個(面の無いコマも入れる)。左右反転だけ。"""
    pan = [p for pg in pages for p in pg['panels']]
    while True:
        xs, ys, ms = [], [], []
        for _ in range(bs):
            p = pan[rng.randrange(len(pan))]
            x, y, m = tx(p['X'], 'x') / 255, tx(p['Y'], 'b'), tx(p['Mp'], 'b')
            if rng.random() < 0.5:
                x, y, m = x[:, ::-1], y[:, ::-1], m[:, ::-1]
            xs.append(x); ys.append(y); ms.append(m)
        yield (torch.from_numpy(np.stack(xs)[:, None].copy()),
               torch.from_numpy(np.stack(ys)[:, None].copy()),
               torch.from_numpy(np.stack(ms)[:, None].copy()))


def loss_fn(logit, y, m):
    bce = Fn.binary_cross_entropy_with_logits(logit, y, reduction='none')
    bce = (bce * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logit) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice


@torch.no_grad()
def predict(net, p, dev):
    """コマの絵 -> 1/4 尺の切り出しの大きさの確率 uint8。"""
    xi = T.fit(p['X'], 'x') if ARM == 'A' else SEL.sfit_any(p['X'], SCALE)
    x = torch.from_numpy(xi[None, None] / 255).float().to(dev)
    with torch.autocast('cuda', dtype=torch.float16):
        q = torch.sigmoid(net(x))[0, 0].float().cpu().numpy()
    q = T.unfit(q, *p['X'].shape) if ARM == 'A' else SEL.sunfit(q, *p['X'].shape, SCALE)
    return (np.clip(q, 0, 1) * 255 + 0.5).astype(np.uint8)


@torch.no_grad()
def monitor_loss(net, pages, dev):
    tot, n = 0.0, 0
    for pg in pages:
        for p in pg['panels']:
            q = np.clip(predict(net, p, dev).astype(np.float32) / 255, 1e-4, 1 - 1e-4)
            m = p['Mp'].astype(bool)
            y = p['Y'][m].astype(np.float32)
            tot += float(-(y * np.log(q[m]) + (1 - y) * np.log(1 - q[m])).sum())
            n += int(m.sum())
    return tot / max(n, 1)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    accum = 2 if '--accum' in sys.argv else 1
    global ARM
    ARM, test_work, seed = args[0], args[1], int(args[2])
    assert ARM in ('A', 'B')
    steps = int(args[3]) if len(args) > 3 else STEPS
    assert test_work in ('ako6', 'ako7')
    out = f'{ROOT}/results/l44_runs/{ARM}_test_{test_work}_seed{seed}' + ('' if steps == STEPS else f'_smoke{steps}')
    os.makedirs(f'{out}/prob', exist_ok=True)
    log = open(f'{out}/train.log', 'a')

    def say(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = T.load(lambda w: w != test_work)
    for pg in train:                                   # 学習は残したコマだけ(登録の母集団)
        pg['panels'] = [p for p in pg['panels'] if (pg['pid'], p['k']) in KEPT]
    train = [pg for pg in train if pg['panels']]
    test = T.load(lambda w: w == test_work)            # 推論は全部のコマ(併記の数のため)。採点で絞る
    tr_ids, te_ids = {p['pid'] for p in train}, {p['pid'] for p in test}
    say(f'L44 腕{ARM}(' + ('長辺 768' if ARM == 'A' else f'倍率 {SCALE:.4f}') + f')試験={test_work} 種={seed} 歩={steps} バッチ {BATCH // accum}×累積{accum}'
        f'  学習頁 {len(train)} / 試験頁 {len(test)}')
    say(f'NC4 学習頁 ∩ 試験頁 = {len(tr_ids & te_ids)}(0 のはず)')
    assert not (tr_ids & te_ids) and train and test
    mon, fit = train[:N_MONITOR], train[N_MONITOR:]
    say(f'  監視 {[p["pid"] for p in mon]}(**何も選ばない**)/ 当てる {len(fit)} 頁・'
        f'{sum(len(p["panels"]) for p in fit)} コマ / 試験 {sum(len(p["panels"]) for p in test)} コマ')

    dev = 'cuda'
    net = UNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.cuda.amp.GradScaler()
    gen = samples(fit, random.Random(seed), BATCH // accum)
    t0, run = time.time(), 0.0
    for s in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y, m = (t.to(dev, non_blocking=True) for t in next(gen))
            with torch.autocast('cuda', dtype=torch.float16):
                logit = net(x)
            loss = loss_fn(logit.float(), y, m) / accum
            scaler.scale(loss).backward()
            run += loss.item()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if s % 200 == 0:
            say(f'  歩 {s}  学習損失 {run / 200:.4f}  {time.time() - t0:.0f}s'
                f'  最大メモリ {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
            run = 0.0
        if s % 2000 == 0 or s == steps:
            net.eval()
            say(f'  歩 {s}  監視 BCE {monitor_loss(net, mon, dev):.4f}(印字だけ)')
            net.train()
    torch.save(net.state_dict(), f'{out}/final.pth')
    net.eval()
    k = 0
    for pg in test:
        for p in pg['panels']:
            cv2.imwrite(f'{out}/prob/{pg["pid"]}__k{p["k"]}.png', predict(net, p, dev))
            k += 1
    say(f'書いた: 最後の歩の重みと試験のコマ {k} 枚の確率 -> {out}')


if __name__ == '__main__':
    main()
