# -*- coding: utf-8 -*-
"""中身が同じ頁の聞き取りの画面(20問 × 2回)。基盤の依頼 `note_ls_content_same_hearing_screen_20261210.md`、
材料は census(`data/census/content_same_hearing_20261210/`)。ユーザーの決定 12-10「全40組、選択肢を足す」。

数を見る前に決めたこと:
  - 回1 = 門(cs_gNN 20組)「この2頁は同じ頁か(片方を残してよいか)」/ 回2 = 同点(cs_tNN 20組)「どの頁を使うか」
  - 全問に「見分けが付かない」。組の中で合成画の sha256 がそろった組(`png_same`=1)はそれを機械の答えとして先に埋める
  - 問う単位は**頁の組**(層ではない)と画面に書く。画は縮小の合成画(長辺 2,048)。画面の拡大を使う
  - **門では年代札・路を出さない**(「同じか」の問いで「新しい方」の読みに寄らないよう。census の但し書き)。
    **同点では路と札を出す**(どれを使うかを選ぶ問いで、札は組の中で同じ。路の違い(done4/done5 など)が判断の材料)
  - 各頁に、描いた層の数・描けない層の印・合成で塗らなかったもの(抽出側の note)を添える
  - 同点の選択肢は 頁a〜頁d を全部置く(組の頁が2つなら c・d は選ばない、と説明に書く)
  - 画は写さず、そのまま `--image-root` で出す(縮小しない。長辺 2,048 で 1回 40〜45枚)
"""
import collections
import csv
import io
import json
import os

import numpy as np
from PIL import Image

SRC = "data/census/content_same_hearing_20261210"
IMG = f"{SRC}/content_same_hearing_images_20261210"
OUT = "data/content_same_hearing_screen_20261210"
NOTE_ALL = ("頁の合成画は抽出側が描いたもの。トーンは網点でなく平らな灰、グラデーション・色調補正・ノンブルは塗っていない。"
            "見た目は CLIP STUDIO と違うことがある")


def main():
    rows = collections.defaultdict(list)
    for r in csv.DictReader(io.open(f"{SRC}/content_same_hearing_20261210.csv", encoding="utf-8-sig", newline="")):
        rows[r["item"]].append(r)
    by = {r["item"]: r for r in csv.DictReader(io.open(f"{SRC}/content_same_hearing_images_by_item_20261210.csv", encoding="utf-8-sig", newline=""))}
    chk = {r["q"]: r for r in csv.DictReader(io.open(f"{SRC}/content_same_hearing_images_check_20261210.csv", encoding="utf-8-sig", newline=""))}
    assert set(rows) == set(by) and len(by) == 40
    os.makedirs(OUT, exist_ok=True)
    parts = {"門": [], "同点": []}
    missing = collections.Counter()
    blanks = collections.Counter()  # 白一色の画のある組(12-11 ユーザー「画面が見えない」→ 1問目が白だった。後ろへ回す)
    for item in sorted(rows):
        b = by[item]
        part = b["part"]
        pages = sorted(rows[item], key=lambda r: r["show"])
        imgs, lines = [], []
        for r in pages:
            q = f"{item}_{r['show']}"
            src = f"{q}_page.png"
            if not os.path.exists(f"{IMG}/{src}") or chk[q]["status"] != "描いた":
                missing[part] += 1
                continue
            bits = [f"描いた層 {r['n_drawn_layers']}"]
            if r["n_unreadable_nonfolder"] != "0":
                bits.append(f"描けない層 {r['n_unreadable_nonfolder']}")
            if chk[q]["note"]:
                bits.append("塗らなかったもの: " + chk[q]["note"])
            where = f"{r['year_label']}・{r['page_path'].split(':', 1)[-1]}" if part == "同点" else ""
            imgs.append({"src": src, "target": True,
                         "caption": f"頁{r['show']}" + (f"({where})" if where else "") + "。" + "・".join(bits)})
        note = f"組 {item}。頁 {len(imgs)} 枚。" + NOTE_ALL
        if item == "cs_g17":
            note += "。この組は2頁ともコマ枠の線が描かれていない(新しい版で保存し直したため。2頁とも同じ)"
        if part == "同点" and len(imgs) == 2:
            note += "。頁は a・b の2つ(c・d は選ばない)"
        elif part == "同点" and len(imgs) == 3:
            note += "。頁は a・b・c の3つ(d は選ばない)"
        blank = [im for im in imgs if (np.asarray(Image.open(f"{IMG}/{im['src']}").convert("L")) < 250).sum() == 0]
        if blank:
            note += f"。この組の画は {len(blank)} 枚が白一色(合成に見える物が無い。描いた層はあるが白か、見えない層だけ)"
            blanks[part] += 1
        it = {"id": item, "version": "", "note": note, "images": imgs, "_blank": bool(blank)}
        if b["png_same"] == "1":
            it["prefill"] = "indistinct"
        parts[part].append(it)

    common_indistinct = {"value": "indistinct", "label": "見分けが付かない",
                         "help": "画を見ても違いが分からない(機械が画の一致で先に埋めた組は、直すときだけ押す)"}
    specs = {
        "門": {
            "interview_id": "content_same_gate_20261210",
            "page_title": "中身が同じ頁の聞き取り(1/2 同じ頁か)",
            "question": "この2頁は同じ頁ですか?(同じなら片方だけを残してよい)",
            "unit": "頁の組(層ではない)。原稿の中で中身がそろって見える2頁",
            "decides": "同じ頁なら、学習・聞き取りの見本では片方だけを使う",
            "choices": [{"value": "same", "label": "同じ頁", "help": "同じ頁。片方を残せばよい"},
                        {"value": "different", "label": "違う頁", "help": "別の頁。両方使う"},
                        common_indistinct],
        },
        "同点": {
            "interview_id": "content_same_tiebreak_20261210",
            "page_title": "中身が同じ頁の聞き取り(2/2 どれを使うか)",
            "question": "この組の頁のうち、どれを使いますか?",
            "unit": "頁の組(層ではない)。同じ頁の写しで、年代札では新しい方が決まらない組",
            "decides": "選んだ頁を学習・聞き取りの見本で使い、ほかは外す",
            "choices": [{"value": "a", "label": "頁a"}, {"value": "b", "label": "頁b"},
                        {"value": "c", "label": "頁c"}, {"value": "d", "label": "頁d"},
                        dict(common_indistinct, help="どれでもよい・違いが分からない(機械が画の一致で先に埋めた組は、直すときだけ押す)")],
        },
    }
    for part, sp in specs.items():
        d = f"{OUT}/{'part1_gate' if part == '門' else 'part2_tiebreak'}"
        os.makedirs(d, exist_ok=True)
        sp["items"] = sorted(parts[part], key=lambda i: i.pop("_blank"))  # 白一色の組は後ろへ(安定な並べ替え)
        json.dump(sp, io.open(f"{d}/questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        n_img = sum(len(i["images"]) for i in parts[part])
        mb = sum(os.path.getsize(f"{IMG}/{im['src']}") for i in parts[part] for im in i["images"]) / 1e6
        print(f"{part}: 問い {len(parts[part])} / 先に埋めた {sum('prefill' in i for i in parts[part])} / 画 {n_img} 枚 {mb:.1f}MB → {d}/questions.json")
    print("白一色の画のある組(後ろへ回した): " + (", ".join(f"{k} {v}" for k, v in blanks.items()) or "0"))
    print("描けずに出さなかった頁: " + (", ".join(f"{k} {v}" for k, v in missing.items()) or "0"))


if __name__ == "__main__":
    main()
