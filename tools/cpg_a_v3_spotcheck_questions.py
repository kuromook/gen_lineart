# -*- coding: utf-8 -*-
"""`.cpg` の a v3 の抜き取り目視の問いの JSON を作る(絵は抽出側 → census → LS)。

画面には判定を出さない(ユーザー 2026-11-30「隠して問う」)。`note` にも組・判定を書かない。
答えの後で `verify_spotcheck` 相当の突き合わせを鍵の表(`a_cpg_v3`・`stratum`)で行う。

使い方:
  python tools/cpg_a_v3_spotcheck_questions.py <絵のフォルダー>
  → <絵のフォルダー>/questions.json。描けなかった絵は理由別に数えて印字し、その item は出さない(規律9)
"""
import collections
import csv
import io
import json
import os
import sys

SAMPLE = "data/comicstudio/cpg_a_v3_spotcheck_sample_PRIVATE_20261130.csv"
PICS = [("_layer.png", "印の層だけ", True), ("_comp.png", "頁(全部の層。文字は描いていない)", False),
        ("_comp_without.png", "頁(機械が外す層を抜いた。文字は描いていない)", False), ("_thumb.jpg", "ComicStudio 自身の縮小画", False)]


def main(img_dir):
    items, missing = [], collections.Counter()
    for r in csv.DictReader(io.open(SAMPLE, encoding="utf-8", newline="")):
        imgs = []
        for suf, cap, tgt in PICS:
            if os.path.exists(os.path.join(img_dir, r["item_id"] + suf)):
                im = {"src": r["item_id"] + suf, "caption": cap}
                if tgt:
                    im["target"] = True
                imgs.append(im)
            else:
                missing[suf] += 1
        if not any(i.get("target") for i in imgs):
            missing["(層の絵が無いので出さない)"] += 1
            continue
        items.append({"id": r["item_id"], "version": r["version"], "images": imgs})
    spec = {
        "interview_id": "cpg_a_v3_spotcheck_20261130",
        "page_title": "ComicStudio の層 抜き取り確認",
        "question": "印の層は、絵から外してよい層ですか?",
        "unit": "層(ComicStudio の頁の1層)",
        "decides": "機械の判定(空・型紙のしみ・形の無いトーンを外す)が合っているかが分かる",
        "choices": [
            {"value": "drop_ok", "label": "外してよい", "help": "何も描いていない・頁に出ない層"},
            {"value": "keep", "label": "外してはだめ", "help": "絵・トーン・頁に出るものがある"},
        ],
        "items": items,
    }
    out = os.path.join(img_dir, "questions.json")
    json.dump(spec, io.open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"問い {len(items)} / 抜き取り 49。無かった絵: " + (", ".join(f"{k} {v}" for k, v in missing.items()) or "0"))
    print(f"書いた: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
