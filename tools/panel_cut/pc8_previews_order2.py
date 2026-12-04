"""PC08: 便2 の 1,733頁に PC07 の推しを値を動かさずに当てる。登録 doc/pc08_register_previews_order2_20261204.md"""
import csv
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc4_text_only_preview import DB, TABLE, score_page  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DLV = ROOT / "data/census/pc2_previews_20261204"
GATE, T = 1_000_000, 0.8354  # PC06 の門・PC07 の t(固定)
OUT = ROOT / "data/pc8"


def work(args):
    page, rs, path = args
    c = duckdb.connect(str(DB), read_only=True)
    tally, out = Counter(), []
    score_page(c, page, rs, path, str(path.relative_to(ROOT.parent)), tally, out)
    c.close()
    return tally, out


def main():
    OUT.mkdir(exist_ok=True)
    chk = list(csv.DictReader(open(DLV / "pc_order2_previews_check_20261204.csv")))
    tally = Counter()
    p2f, sha = {}, {}
    for r in chk:
        if r["state"] != "写した":
            tally[f"page dropped: state={r['state']}"] += 1; continue
        p2f[r["page_path"]] = DLV / "pc_order2_previews_20261204" / r["file"]; sha[r["page_path"]] = r["sha256"]
    bypage = defaultdict(list)
    for l in open(TABLE):
        r = json.loads(l)
        if r["page_path"] in p2f:
            bypage[r["page_path"]].append(r)
    tally["pages with rows"] = len(bypage)
    out = []
    with Pool(8) as pool:
        for t, o in pool.imap_unordered(work, [(p, rs, p2f[p]) for p, rs in sorted(bypage.items())], chunksize=4):
            tally.update(t); out.extend(o)
    for r in out:
        x0, y0, x1, y1 = r["bbox"]
        r["inB"] = r["area"] < GATE and (y1 - y0) > (x1 - x0)
        r["guess"] = r["excluded"] is None and r["inB"] and r["s_text"] >= T
        r["preview_sha"] = sha[r["page_path"]]
    print(f"PC08 便2  t={T} 門B=area<{GATE:,} かつ h>w")
    for k in sorted(tally):
        print(f"    {k}: {tally[k]}")
    for era in ("pre2023b", "2023b+"):
        e = [r for r in out if r["era"] == era]
        pos = [r for r in e if r["excluded"] == "monologue_under_text"]
        posB = [r for r in pos if r["inB"]]
        rem = [r for r in e if r["excluded"] is None]
        remB = [r for r in rem if r["inB"]]
        g = [r for r in remB if r["s_text"] >= T]
        print(f"\n[{era}] 行 {len(e)} / 頁 {len({r['page_path'] for r in e})}")
        print(f"  text 下の正 {len(pos)}、うち門B {len(posB)}(門B が落とした正 {len(pos)-len(posB)}: 面積≥1M {sum(r['area']>=GATE for r in pos)} / 横長 {sum(r['area']<GATE and not r['inB'] for r in pos)})")
        if posB:
            k = sum(r["s_text"] >= T for r in posB)
            print(f"  正の再現(t 以上 / 門B の正): {k} / {len(posB)} = {k/len(posB):.3f}  (棒 >= 0.80。手元 555頁では 73/81 = 0.901)")
        else:
            print("  正の再現: 門B の正が 0 —— 判定できない")
        print(f"  残る {len(rem)}、うち門B {len(remB)}、推し {len(g)}")
        print("  推し 作品ごと:", dict(Counter(r["work"] for r in g).most_common()))
        print("  正の再現 作品ごと(門B の正の在る作品): " + ", ".join(
            f"{w} {sum(r['s_text']>=T for r in posB if r['work']==w)}/{sum(r['work']==w for r in posB)}" for w in sorted({r['work'] for r in posB})))
    g = [r for r in out if r["guess"]]
    dup = Counter(r["preview_sha"] for r in out)
    shared = {s for s in dup if len({r['page_path'] for r in out if r['preview_sha'] == s}) > 1}
    print(f"\n[参考] 推しのうち、同じ sha の preview を他の頁と共有する頁の行: {sum(r['preview_sha'] in shared for r in g)} / {len(g)}(落とさず数えた)")
    with open(OUT / "pc8_previews_order2_20261205.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"→ {OUT}/pc8_previews_order2_20261205.jsonl(追跡外)")


if __name__ == "__main__":
    main()
