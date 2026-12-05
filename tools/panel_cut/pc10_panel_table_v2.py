"""コマの表 v2: v1 の行と列はそのまま、mask_file の起点をそろえ、作者の裁定と推しの列を足す。
ユーザー 12-05「ｙ」。推しは PC07(t)・PC08(年代の棒)・PC09(的中 19/20)の登録のとおり"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / "data/pc3/panel_table_v1_20261204.jsonl"
OUT = ROOT / "data/pc10"
GATE, T = 1_000_000, 0.8354
K = lambda r: (r["page_path"], r["layer_id"], r["comp_idx"])


def main():
    rows = [json.loads(l) for l in open(V1)]
    sc = {}
    for f in ("data/pc4/pc4_text_only_preview_20261204.jsonl", "data/pc8/pc8_previews_order2_20261205.jsonl"):
        for l in open(ROOT / f):
            r = json.loads(l)
            sc[K(r)] = (r, f.split("/")[1])
    # 作者の裁定(シートの選び方は各回のスクリプトと同じ)
    rul = {}
    for r in json.load(open(ROOT / "data/pc4/pc6_top20_tall_20261204.json")):
        rul[K(r)] = ("monologue", "author_20261204_pc06_top20")
    for r in json.load(open(ROOT / "data/pc7/boundary20_20261204.json")):
        rul[K(r)] = ("panel", "author_20261204_pc07_below_t")
    p8 = [json.loads(l) for l in open(ROOT / "data/pc8/pc8_previews_order2_20261205.jsonl")]
    below = lambda era, n: sorted([r for r in p8 if r["excluded"] is None and r["inB"] and r["s_text"] < T and r["era"] == era], key=lambda r: -r["s_text"])[:n]
    sheet8 = below("pre2023b", 5) + below("2023b+", 5)  # PC08 シート 11〜20
    for i, r in enumerate(sheet8, 11):
        rul[K(r)] = ("monologue" if i == 11 else "panel", "author_20261205_pc08_sheet")
    low20 = sorted([r for r in p8 if r["guess"] and r["n_ink_comp"] > 0], key=lambda r: r["s_text"])[:20]
    for i, r in enumerate(low20, 1):
        rul[K(r)] = ("not_monologue" if i == 4 else "monologue", "author_20261205_pc09_low20")
    tally = Counter()
    for r in rows:
        mf = r["mask_file"]
        if mf.startswith("lineart/"):
            r["mask_file"] = "../" + mf; tally["mask_file root fixed (lineart/ -> ../lineart/)"] += 1
        assert (ROOT / r["mask_file"]).exists(), r["mask_file"]
        s = sc.get(K(r))
        r["score_source"] = s[1] if s else None
        r["s_text"] = s[0]["s_text"] if s else None
        r["n_ink_comp"] = s[0]["n_ink_comp"] if s else None
        x0, y0, x1, y1 = r["bbox"]
        g = None
        if s and r["excluded"] is None and r["era"] == "pre2023b" and r["area"] < GATE and (y1 - y0) > (x1 - x0) and r["s_text"] >= T:
            g = "empty_box_guess_v1" if r["n_ink_comp"] == 0 else "monologue_guess_v1"
        r["guess"] = g
        r["guess_params"] = f"pre2023b, area<{GATE}, h>w, s_text>={T} (PC04 instrument on CanvasPreview 1/4)" if g else None
        r["author_ruling"], r["ruling_src"] = rul.pop(K(r), (None, None))
        r["instrument_v2"] = "pc10_panel_table_v2"
        tally[f"scored: {r['score_source']}"] += 1
        tally[f"guess: {g}"] += 1
        tally[f"ruling: {r['author_ruling']}"] += 1
    assert not rul, rul
    OUT.mkdir(exist_ok=True)
    p = OUT / "panel_table_v2_20261205.jsonl"
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "SHA256SUMS").write_text(f"{h}  {p.name}\n")
    print(f"v2 行 {len(rows)}  sha256 {h}")
    for k in sorted(tally, key=str):
        print(f"    {k}: {tally[k]}")
    both = Counter((r["guess"], r["author_ruling"]) for r in rows if r["guess"] or r["author_ruling"])
    print("  [推し × 裁定]", dict(both))
    print("  [推し 作品ごと]", dict(Counter((r["guess"], r["work"]) for r in rows if r["guess"])))


if __name__ == "__main__":
    main()
