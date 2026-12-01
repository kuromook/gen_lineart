# -*- coding: utf-8 -*-
"""`.cpg` の名前の聞き取り 第1回(絵つき)の画面を作る。絵は抽出側 → census → LS(12-01)。

数を見る前に決めたこと:
  - 20行 = 20問(30問以下。1回で出す)。**12-01 改: 行16 三本消しは黒消し(Q)の見込みで問わない → 19問。行の表は変えず、空いた行は埋めない**。行の順は表の順位のまま
  - 1問に見本の層 2つ。見本ごとに: 層だけ(縮小は濃い方)/ 頁の合成(平均で縮める)/ ComicStudio 自身の縮小画 /
    層に描いた所があれば原寸の切り出し(層と頁)。長い辺は 3,000 画素まで。見開きは分けない(層の在りかは切り出しで見る)
  - テキストの行(行1)は抽出側が描かないので、見本の頁の縮小画を1枚だけ添え、「吹き出しなどの文字の層」と書く。名前は出さない
  - 問いに範囲を書く: 描き文字・黒消しは別の track の持ち分で、ここでは外さない(ユーザー 11-30)
  - `.clip` で確定の名前(行3・行4)は「よい」を初期値に置く(作者の前の答え)
  - 白で描いた層(層の画が白一色なのに画素がある)はそう書く(12-01 に足した。行3・行9 の見本の画が白一色だったため)
  - 濃度の但し書き: 合成に濃度 0 のトーンを灰で描いた頁はそう書く / 見本のトーンで濃度が読めず 0.5 で描いたものはそう書く
"""
import csv
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpg_a_v3_spotcheck_round2 import shrink  # noqa: E402  (長い辺 3,000 画素)

Image.MAX_IMAGE_PIXELS = None
SRC = "data/census/cpg_name_hearing_sample_images_20261201"
IMG = f"{SRC}/cpg_name_hearing_sample_images_20261201"
TABLE = f"{SRC}/cpg_name_hearing_sample_images_table_20261201.csv"
ROWS = "data/comicstudio/cpg_name_hearing_round1_v2_rows_20261130.csv"
OUT = "data/comicstudio/cpg_name_hearing_round1_v2_screen_20261201"
PAD = 200
# 問わない行: Track Q の持ち分(黒消し・描き文字)と分かった名前。描き文字を名前に含む行は行の表の段階で落としてある
Q_SCOPE = {"三本消し": "黒消しの可能性が高い。ユーザー 2026-12-01「先の20行で3本消しは黒消しの可能性が高い」"}


def sample_images(t, out):
    sid = t["sample_id"]
    L = np.asarray(Image.open(f"{IMG}/{sid}_layer.png").convert("L"))
    C = np.asarray(Image.open(f"{IMG}/{sid}_comp.png").convert("L"))
    ls, f = shrink(L, "min")
    cs, _ = shrink(C, "mean")
    Image.fromarray(ls).save(f"{out}/{sid}_layer.png")
    Image.fromarray(cs).save(f"{out}/{sid}_comp.png")
    th = Image.open(f"{IMG}/{sid}_thumb.jpg").convert("L")
    th.save(f"{out}/{sid}_thumb.png")
    tag = f"見本{'ab'.index(sid[-1]) + 1}"
    lnote = "。トーンの濃さが読めず 50% の灰で描いた" if t["ext"] == ".ctn" else ""
    npx = int(t["layer_note"].split("画素")[-1].split()[0]) if "画素" in t["layer_note"] else 0
    if not (L < 255).any() and npx:
        lnote += f"。白で描いた画素 {npx:,} 個があり、白地では見えない(頁の合成で黒を消している所を見る)"
    cnote = (f"。濃さ 0 のトーン {t['n_comp_density0']} 層を灰で描いた(実際の見え方と違うかもしれない)"
             if int(t["n_comp_density0"] or 0) else "")
    imgs = [{"src": f"{sid}_layer.png", "caption": f"{tag}: 問う名前の層だけ(1/{f} に縮小、小さな形が消えないよう濃い方で縮めた{lnote})", "target": True},
            {"src": f"{sid}_comp.png", "caption": f"{tag}: 頁(表示している層の合成。文字は描いていない。1/{f} に縮小{cnote})"},
            {"src": f"{sid}_thumb.png", "caption": f"{tag}: ComicStudio 自身の縮小画"}]
    nz = np.argwhere(L < 255)
    crop = "なし"
    if len(nz):
        y0, x0 = np.maximum(nz.min(0) - PAD, 0)
        y1, x1 = nz.max(0) + PAD
        if (y1 - y0) * (x1 - x0) <= 3000 * 3000:
            Image.fromarray(L[y0:y1, x0:x1]).save(f"{out}/{sid}_layer_crop.png")
            Image.fromarray(C[y0:y1, x0:x1]).save(f"{out}/{sid}_comp_crop.png")
            imgs.insert(1, {"src": f"{sid}_layer_crop.png", "caption": f"{tag}: 層の描いた所(原寸の切り出し)"})
            imgs.insert(2, {"src": f"{sid}_comp_crop.png", "caption": f"{tag}: 同じ所の頁(原寸の切り出し)"})
            crop = "あり"
        else:
            crop = "広すぎて省いた"
    print(f"  {sid} {t['ext']} 縮小 1/{f} 非白 {len(nz):>9,} 切り出し {crop} 合成の濃度0 {t['n_comp_density0']}")
    return imgs


def main():
    os.makedirs(f"{OUT}/img", exist_ok=True)
    tab = {r["sample_id"]: r for r in csv.DictReader(io.open(TABLE, encoding="utf-8", newline=""))}
    assert all(r["error"] == "" and r["layer_state"] == "描いた" for r in tab.values())
    items = []
    dropped = []
    for r in csv.DictReader(io.open(ROWS, encoding="utf-8-sig", newline="")):
        i = int(r["rank"])
        if r["show_name"] in Q_SCOPE:
            dropped.append(f"行{i}({Q_SCOPE[r['show_name']]})")
            continue
        ids = r["sample_ids"].split()
        print(f"行{i} {r['kind']} 見本 {len(ids)}")
        if r["ext"] == ".ctx":
            src = tab["n02a"]  # テキストは描けないので、見本の頁の縮小画を1枚(吹き出しの文字が見える)
            Image.open(f"{IMG}/{src['sample_id']}_thumb.jpg").convert("L").save(f"{OUT}/img/ctx_thumb.png")
            imgs = [{"src": "ctx_thumb.png", "target": True,
                     "caption": "テキストの層は描けないので、頁の縮小画だけ。吹き出しの台詞などの文字がテキストの層"}]
            head = "テキストの層 全部(名前は出しません。台詞などの文字の層)"
        else:
            imgs = [im for s in ids for im in sample_images(tab[s], f"{OUT}/img")]
            head = "トーンの層 全部" if r["ext"] == ".ctn" else f"名前「{r['show_name']}」の{r['kind']}の層"
        note = (f"行{i}: {head}。ComicStudio の頁で {int(r['n_layers']):,} 層・{r['n_works']} 作品"
                + (f"。見本は {len(ids)} 層(別の作品から)" if ids else ""))
        it = {"id": f"r{i:02d}", "version": "v4/v5", "note": note, "images": imgs}
        if r["prefill"]:
            it["prefill"] = "ok"
            it["note"] += "。初期値「よい」は CLIP STUDIO の原稿での前の答え(同じ名前)"
        items.append(it)
    spec = {
        "interview_id": "cpg_name_hearing_round1_v2_20261201",
        "page_title": "ComicStudio の層の名前 聞き取り(第1回)",
        "question": "この種・この名前の層は、どの頁でも「絵から除外」してよいですか?(描き文字・黒消しは別に扱うので、ここでは除外しない=「だめ」)",
        "unit": "層の名前と種別(ComicStudio の頁の層。見本は2つだけで、同じ名前の層はほかの頁にも在る)",
        "decides": "答えが「よい」の名前は、ComicStudio の全部の頁でその名前の層を機械が絵から外す",
        "choices": [
            {"value": "ok", "label": "よい", "help": "どの頁でも絵ではない層(枠・トンボ・メモなど)"},
            {"value": "ng", "label": "だめ", "help": "絵の層がある・頁によって違う"},
        ],
        "items": items,
    }
    json.dump(spec, io.open(f"{OUT}/questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    sz = sum(os.path.getsize(f"{OUT}/img/{f}") for f in os.listdir(f"{OUT}/img"))
    print("問わない行: " + ("; ".join(dropped) or "0"))
    print(f"問い {len(items)}(初期値あり {sum('prefill' in it for it in items)})/ 絵 {len(os.listdir(OUT + '/img'))} 枚 {sz / 1e6:.1f}MB → {OUT}/questions.json")


if __name__ == "__main__":
    main()
