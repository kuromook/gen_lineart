# -*- coding: utf-8 -*-
"""`.cpg` の a v3 の抜き取り目視、通しの問い直し(第3回)。

ユーザー 2026-11-30「正直この49枚の聞き取りは少し怪しいようだ　以前より軽くできているなら改めて通しで聞き取りをしたほうがいいかもしれない」
/ 同日「今度から30枚以下でやってほしい」。

数を見る前に決めたこと:
  - 49層のうち cs23・cs32 を除く 47層(この2層は濃度 0 のトーンが白く描かれる絵の欠陥があり、届いた絵では問えない)
  - 絵の作り方は第2回と同じ(`cpg_a_v3_spotcheck_round2.build_items`: 見開きは左右に分ける、長い辺 3,000 画素、
    層の絵は濃い方で縮める、描いた層は原寸の切り出しを足す)→ 65問
  - seed 固定で並べ替え、22・22・21 の3回に分ける(1回 30問以下)。**同じ層の左右は同じ回に入れない**ことはしない
    (並べ替えに任せる。左右の答えが割れたら層は「外してはだめ」と読む = 外してよいのは左右とも「外してよい」のとき)
  - 判定・組は画面に出さない。第1回・第2回の答えは初期値に置かない
"""
import io
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpg_a_v3_spotcheck_round2 import build_items  # noqa: E402

OUT = "data/comicstudio/cpg_a_v3_spotcheck_round3_20261130"
IDS = [f"cs{i:02d}" for i in range(1, 50) if i not in (23, 32)]
SEED = 20261130 + 3
PARTS = 3


def main():
    items = build_items(IDS, f"{OUT}/img")
    rng = random.Random(SEED)
    rng.shuffle(items)
    n = len(items)
    cuts = [round(n * k / PARTS) for k in range(PARTS + 1)]
    for k in range(PARTS):
        part = items[cuts[k]:cuts[k + 1]]
        d = f"{OUT}/part{k + 1}"
        os.makedirs(d, exist_ok=True)
        spec = {
            "interview_id": f"cpg_a_v3_spotcheck_round3_part{k + 1}_20261130",
            "page_title": f"ComicStudio の層 抜き取り確認(通し {k + 1}/{PARTS})",
            "question": "印の層は、絵から外してよい層ですか?",
            "unit": "層(ComicStudio の頁の1層。見開きは片方の頁ずつ)",
            "decides": "機械の判定(空・型紙のしみ・形の無いトーンを外す)が合っているかが分かる",
            "choices": [
                {"value": "drop_ok", "label": "外してよい", "help": "何も描いていない・頁に出ない層"},
                {"value": "keep", "label": "外してはだめ", "help": "絵・トーン・頁に出るものがある"},
            ],
            "items": part,
        }
        json.dump(spec, io.open(f"{d}/questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"part{k + 1}: 問い {len(part)} → {d}/questions.json(絵は --image-root {OUT}/img)")
    print(f"計 {n} 問 / 層 {len(IDS)}")


if __name__ == "__main__":
    main()
