# -*- coding: utf-8 -*-
"""`.cpg` の a v3 の抜き取り目視の問い直し(ユーザー 2026-11-30「あらためて問い直したほうがよいだろう　今度は重くならないよう、
縮小なり、見開きならページをわけるなりして」)。第1回は Chrome が 48問目で描けなくなった(原寸 4枚 × 49問)。

問い直す層(数を見る前に決めた。理由つき):
  cs26・cs30・cs31 —— 札ありで「外してはだめ」(ユーザー「トーンもしくはグレーで形があった」)
  cs44 —— 札ありで「分からない」 / cs48・cs49 —— 答えなし(48問目で表示が落ちた)
  cs27・cs28 —— cs26 と同じ型紙のしみで「外してよい」。同じ層の答えがそろうかを見る比べ
  (cs23・cs32 は濃度 0 のトーンが白く描かれる絵の欠陥があり、届いた絵では問い直せないので入れない)

絵の作り方(届いた絵から作るだけ。新しい原稿の情報は作らない):
  - 見開き(横 > 縦)は左右の半分に分け、別の問いにする(右が先。漫画の頁の順)
  - 長い辺を最大 3,000 画素に縮める。**層の絵は区画の中の最も濃い値で縮める**(小さな形が縮小で消えないように)。
    合成と縮小画は平均で縮める
  - 層に描いたものがあれば、その在りかを原寸で切り出した絵を足す(周り 200 画素)
  - 判定・組は画面に出さない(ユーザー「隠して問う」)
"""
import csv
import io
import json
import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SRC = "data/census/cpg_a_v3_spotcheck_images_20261130/cpg_a_v3_spotcheck_images_20261130"
OUT = "data/comicstudio/cpg_a_v3_spotcheck_round2_20261130"
SAMPLE = "data/comicstudio/cpg_a_v3_spotcheck_sample_PRIVATE_20261130.csv"
ITEMS = ["cs26", "cs27", "cs28", "cs30", "cs31", "cs44", "cs48", "cs49"]
MAXSIDE = 3000
PAD = 200


def shrink(a, mode):
    h, w = a.shape
    f = max(1, -(-max(h, w) // MAXSIDE))  # 切り上げ
    if f == 1:
        return a, 1
    H, W = -(-h // f) * f, -(-w // f) * f
    b = np.full((H, W), 255, np.uint8)
    b[:h, :w] = a
    b = b.reshape(H // f, f, W // f, f)
    return (b.min(axis=(1, 3)) if mode == "min" else b.mean(axis=(1, 3)).round().astype(np.uint8)), f


def halves(a, spread):
    if not spread:
        return [("", a)]
    w = a.shape[1]
    return [("右頁", a[:, w // 2:]), ("左頁", a[:, :w // 2])]


def build_items(ids, out):
    """層ごとに軽い絵を作り、問いの item の列を返す(見開きは左右で2つ)。第3回(通し)からも使う。"""
    os.makedirs(out, exist_ok=True)
    OUT = out
    ver = {r["item_id"]: r["version"] for r in csv.DictReader(io.open(SAMPLE, encoding="utf-8", newline=""))}
    items = []
    for i in ids:
        L = np.asarray(Image.open(f"{SRC}/{i}_layer.png").convert("L"))
        Cc = np.asarray(Image.open(f"{SRC}/{i}_comp.png").convert("L"))
        Cw = np.asarray(Image.open(f"{SRC}/{i}_comp_without.png").convert("L"))
        th = Image.open(f"{SRC}/{i}_thumb.jpg").convert("L")
        spread = L.shape[1] > L.shape[0]
        # 縮小画は画布の大きさに合わせてから分ける
        Th = np.asarray(th.resize((L.shape[1] // 8, L.shape[0] // 8), Image.BICUBIC))
        for (side, l), (_, c), (_, w), (_, t) in zip(halves(L, spread), halves(Cc, spread), halves(Cw, spread), halves(Th, spread)):
            sid = f"{i}{'_R' if side == '右頁' else '_L' if side == '左頁' else ''}"
            ls, f = shrink(l, "min")
            cs, _ = shrink(c, "mean")
            ws, _ = shrink(w, "mean")
            Image.fromarray(ls).save(f"{OUT}/{sid}_layer.png")
            Image.fromarray(cs).save(f"{OUT}/{sid}_comp.png")
            Image.fromarray(ws).save(f"{OUT}/{sid}_comp_without.png")
            Image.fromarray(t).save(f"{OUT}/{sid}_thumb.png")
            note = f"1/{f} に縮小" + (f"・{side}" if side else "")
            imgs = [{"src": f"{sid}_layer.png", "caption": f"印の層だけ({note}。小さな形が消えないよう濃い方で縮めた)", "target": True},
                    {"src": f"{sid}_comp.png", "caption": f"頁(全部の層。文字は描いていない。{note})"},
                    {"src": f"{sid}_comp_without.png", "caption": f"頁(機械が外す層を抜いた。文字は描いていない。{note})"},
                    {"src": f"{sid}_thumb.png", "caption": "ComicStudio 自身の縮小画" + (f"({side})" if side else "")}]
            nz = np.argwhere(l < 255)
            if len(nz):
                y0, x0 = np.maximum(nz.min(0) - PAD, 0)
                y1, x1 = nz.max(0) + PAD
                if (y1 - y0) * (x1 - x0) <= 3000 * 3000:
                    Image.fromarray(l[y0:y1, x0:x1]).save(f"{OUT}/{sid}_layer_crop.png")
                    Image.fromarray(c[y0:y1, x0:x1]).save(f"{OUT}/{sid}_comp_crop.png")
                    imgs.insert(1, {"src": f"{sid}_layer_crop.png", "caption": "印の層の描いた所(原寸の切り出し)"})
                    imgs.insert(2, {"src": f"{sid}_comp_crop.png", "caption": "同じ所の頁(原寸の切り出し)"})
            items.append({"id": sid, "version": ver[i], "images": imgs})
            print(f"{sid:<8} 縮小 1/{f}  層の非白 {int((l < 255).sum()):>8,}  切り出し {'あり' if len(imgs) > 4 else 'なし'}")
    return items


def main():
    items = build_items(ITEMS, OUT)
    # 並べ替え(同じ層の左右と、同じしみの3問が続かないように固定の順)
    order = ["cs31_R", "cs27", "cs44_R", "cs30", "cs48_R", "cs26", "cs49_R", "cs31_L", "cs28", "cs44_L", "cs48_L", "cs49_L"]
    byid = {it["id"]: it for it in items}
    assert sorted(order) == sorted(byid), (sorted(order), sorted(byid))
    spec = {
        "interview_id": "cpg_a_v3_spotcheck_round2_20261130",
        "page_title": "ComicStudio の層 抜き取り確認(問い直し)",
        "question": "印の層は、絵から外してよい層ですか?",
        "unit": "層(ComicStudio の頁の1層。見開きは片方の頁ずつ)",
        "decides": "機械の判定(空・型紙のしみ・形の無いトーンを外す)が合っているかが分かる",
        "choices": [
            {"value": "drop_ok", "label": "外してよい", "help": "何も描いていない・頁に出ない層"},
            {"value": "keep", "label": "外してはだめ", "help": "絵・トーン・頁に出るものがある"},
        ],
        "items": [byid[k] for k in order],
    }
    json.dump(spec, io.open(f"{OUT}/questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"問い {len(order)}。書いた: {OUT}/questions.json")


if __name__ == "__main__":
    main()
