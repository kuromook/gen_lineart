# -*- coding: utf-8 -*-
"""R3e 第2段の聞き取り画面: R3d の17頁でペン入れ(元の「線画」 ∪ 聞き直しの「ペン入れ」)と答えた層だけを並べ、中を分けてもらう。
ユーザー 12-06(逐語):「その後、線画だけ（下絵・分からない・どちらでもない（かき文字や効果線、資料等）をぬいたもの）にして裁定をする」
登録: config/prereg_r3e2_pen_split_20261206.md
選ぶもの: 線画 / 線の書き足し / ベタ / 分からない。1層に混ざっているときは多い方を選び、頁の一言欄に書く(ボタンは出現数に合わせる)
画と縮小画は R3d の便1・便2 のもの。頁の問いは無し。
出力: data/census/r3d_20261205/questions_r3e2_split.json
使い方: ./venv/bin/python tools/r3/build_r3e2_split.py
"""
import collections, json

V = "data/census/r3d_20261205"
SRC = [(V + "/questions_r3d_b1.json", V + "/r3d_b1_answers.jsonl"), (V + "/questions_r3d_b2.json", V + "/r3d_b2_answers.jsonl")]
REH = V + "/r3e_rehear_answers.jsonl"
OUT = V + "/questions_r3e2_split.json"


def last_of(path):
    d = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            d[r["item_id"]] = r["value"]
    return d


def main():
    reh = last_of(REH)
    pages, n, why = [], 0, collections.Counter()
    for qp, ap in SRC:
        last = last_of(ap)
        for pg in json.load(open(qp, encoding="utf-8"))["pages"]:
            keep = []
            for ly in pg["layers"]:
                v, w = last[ly["id"]], reh.get(ly["id"])
                if v == "line":
                    why["前の答え 線画"] += 1
                    keep.append(dict(ly, badges=ly["badges"] + ["前の答え: 線画"]))
                elif w == "pen":
                    why["聞き直しで ペン入れ"] += 1
                    keep.append(dict(ly, badges=ly["badges"] + ["聞き直しで: ペン入れ"]))
                else:
                    why["入れない(%s%s)" % (v, "→" + w if w else "")] += 1
            if keep:
                pages.append(dict(pg, layers=keep))
                n += len(keep)
    spec = {
        "interview_id": "r3e2_split_20261206",
        "page_title": "R3e 第2段 ペン入れの中を分ける 17頁",
        "question": "このペン入れの層は、線画・線の書き足し・ベタのどれですか",
        "unit": "層(ペン入れと答えた層だけ。頁ごとに並べています)",
        "decides": "頁の線画の層の組(ペン入れの中で)",
        "note": "1層に線画とベタなどが混ざっているときは、多い方を選び、頁の一言欄に「層 番号: 混ざっている」と書いてください。下絵・描き文字などの層はこの画面に出ていません",
        "choices": [{"value": "line", "label": "線画"},
                    {"value": "add", "label": "線の書き足し"},
                    {"value": "beta", "label": "ベタ"},
                    {"value": "__unknown__", "label": "分からない"}],
        "pages": pages,
    }
    json.dump(spec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ok", OUT, len(pages), "頁", n, "層 / 内訳", dict(why))


if __name__ == "__main__":
    main()
