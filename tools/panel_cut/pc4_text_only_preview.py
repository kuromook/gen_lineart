"""PC04: 1/4 の合成画(CanvasPreview)でコマの領域に「字しかない」を並べる。登録 doc/pc04_register_text_only_preview_20261204.md"""
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data/pc3/panel_table_v1_20261204.jsonl"
DB = ROOT.parent / "census_db/manuscripts.duckdb"
OUT = ROOT / "data/pc4"
SHRINK = 3
INK = 128
TONE_LO, TONE_HI, TONE_MAX = 32, 223, 0.20


def stem(p):
    a = p.split("\\")[2:]
    a[-1] = a[-1][:-5]
    return "_".join(a)


def mask_path(mf):
    p = ROOT / mf
    return p if p.exists() else ROOT.parent / mf


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    # 同点は平均順位
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    r = np.empty_like(ranks)
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = r[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prev = {}
    for root, _, fs in os.walk(ROOT.parent / "lineart/data/incoming_manuscript"):
        for f in fs:
            if f.endswith("_preview.png"):
                prev.setdefault(re.sub(r"^\d+_", "", f)[:-12], Path(root) / f)
    c = duckdb.connect(str(DB), read_only=True)
    rows = [json.loads(l) for l in open(TABLE)]
    bypage = defaultdict(list)
    for r in rows:
        if stem(r["page_path"]) in prev:
            bypage[r["page_path"]].append(r)
    tally = Counter()
    out = []
    for page, rs in sorted(bypage.items()):
        pw, ph = c.execute("select preview_w, preview_h from pages where page_path=?", [page]).fetchone()
        im = cv2.imread(str(prev[stem(page)]), cv2.IMREAD_UNCHANGED)
        if (im.shape[1], im.shape[0]) != (pw, ph):
            tally["dropped: preview_size_mismatch"] += len(rs)
            continue
        if im.shape[2] == 4:
            a = im[..., 3:4].astype(np.float32) / 255
            im = (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        cache = {}
        for r in rs:
            if r["excluded"] in ("hidden", "mosaic"):
                tally[f"not used: {r['excluded']}"] += 1
                continue
            mf = r["mask_file"]
            if mf not in cache:
                m = cv2.imread(str(mask_path(mf)), cv2.IMREAD_GRAYSCALE)
                big = (m >= 128).astype(np.uint8)
                n, lab = cv2.connectedComponents(big, connectivity=8)
                cache[mf] = lab
            lab = cache[mf]
            x0, y0, x1, y1 = r["bbox"]
            sub = lab[y0:y1, x0:x1]
            ids, cnt = np.unique(sub[sub > 0], return_counts=True)
            comp = (lab == ids[np.argmax(cnt)]).astype(np.uint8) * 255
            small = cv2.resize(comp, (pw, ph), interpolation=cv2.INTER_AREA) >= 128
            reg = cv2.erode(small.astype(np.uint8), np.ones((2 * SHRINK + 1, 2 * SHRINK + 1), np.uint8)) > 0
            if reg.sum() == 0:
                tally["dropped: region_empty_after_shrink"] += 1
                continue
            ys, xs = np.nonzero(reg)
            diag = float(np.hypot(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
            g = gray[reg]
            tone = float(((g >= TONE_LO) & (g <= TONE_HI)).mean())
            ink = ((gray < INK) & reg).astype(np.uint8)
            n, _l, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            if n <= 1:
                big_diag, ink_frac = 0.0, 0.0
            else:
                big_diag = float(max(np.hypot(w, h) for w, h in st[1:, 2:4]))
                ink_frac = float(ink.sum() / reg.sum())
            s_text = 0.0 if tone > TONE_MAX else 1 - big_diag / diag
            tally[f"used: {r['excluded'] or 'remaining'}"] += 1
            out.append({**{k: r[k] for k in ("page_path", "layer_id", "comp_idx", "how", "bbox", "area", "excluded", "work", "era", "kname")},
                        "s_text": s_text, "s_area": -r["area"], "tone": tone, "big_diag_ratio": big_diag / diag,
                        "ink_frac": ink_frac, "n_ink_comp": n - 1, "preview": str(prev[stem(page)].relative_to(ROOT.parent))})

    print("PC04 1/4 の合成画で「字しかない」を並べる")
    for k in sorted(tally):
        print(f"    {k}: {tally[k]}")
    pos = [o for o in out if o["excluded"] == "monologue_under_text"]
    neg = [o for o in out if o["excluded"] is None]
    print(f"\n正(text 下){len(pos)} / 残る {len(neg)}  年代: " + str(Counter(o['era'] for o in out)))
    for key in ("s_text", "s_area"):
        print(f"    AUC {key}: {auc(np.array([o[key] for o in pos]), np.array([o[key] for o in neg])):.4f}")
    print("    AUC 乱数(帰無): 0.5")
    print("\n[作品ごと(正の在る作品): 正 / 残る / AUC s_text / AUC s_area]")
    for w in sorted({o["work"] for o in pos}):
        p = [o for o in pos if o["work"] == w]
        q = [o for o in neg if o["work"] == w]
        if q:
            print(f"    {w}: {len(p)} / {len(q)} / {auc(np.array([o['s_text'] for o in p]), np.array([o['s_text'] for o in q])):.3f}"
                  f" / {auc(np.array([o['s_area'] for o in p]), np.array([o['s_area'] for o in q])):.3f}")
    print("\n[正の s_text の分位 0/10/50/90/100%]", [round(float(np.percentile([o['s_text'] for o in pos], q)), 3) for q in (0, 10, 50, 90, 100)])
    print("[残るの s_text の分位 0/50/90/99/100%]", [round(float(np.percentile([o['s_text'] for o in neg], q)), 3) for q in (0, 50, 90, 99, 100)])
    print("[正の tone > 0.20(s_text=0 にされた)]", sum(o["tone"] > TONE_MAX for o in pos), "/ 残る", sum(o["tone"] > TONE_MAX for o in neg))
    with open(OUT / "pc4_text_only_preview_20261204.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"\n→ {OUT}/pc4_text_only_preview_20261204.jsonl(追跡外)")


if __name__ == "__main__":
    main()
