# -*- coding: utf-8 -*-
"""R3e 第1段の聞き直し: R3d の17頁で作者が「どちらでもない」と答えた層だけを、ペン入れ(線画・線の書き足し・ベタ)の定義で聞き直す画面を作る。
群の名前: ユーザー 12-06「ペン入れで」(「線画」の名前の群は後で見返すと混乱する、の答え)
ユーザー 12-06(逐語):「いったん ベタ・線の書き足し・線画　を一つまとまりとして「線画」として裁定することにする」
  範囲: ユーザー 12-06 の答え「R3d 17頁の「どちらでもない」225層」
選ぶもの: ペン入れ(線画・線の書き足し・ベタ)/ どちらでもない(描き文字・効果線・資料など)/ 分からない
画と縮小画は R3d の便1・便2 のものをそのまま使う(questions_r3d_b1.json / b2.json から写す)。頁の問いは無し。
出力: data/census/r3d_20261205/questions_r3e_rehear.json
使い方: ./venv/bin/python tools/r3/build_r3e_rehear.py
"""
import collections, json

V = "data/census/r3d_20261205"
SRC = [(V + "/questions_r3d_b1.json", V + "/r3d_b1_answers.jsonl"), (V + "/questions_r3d_b2.json", V + "/r3d_b2_answers.jsonl")]
OUT = V + "/questions_r3e_rehear.json"


def main():
    pages, n, seen = [], 0, collections.Counter()
    for qp, ap in SRC:
        last = {}
        for l in open(ap, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                last[r["item_id"]] = r["value"]
        for pg in json.load(open(qp, encoding="utf-8"))["pages"]:
            keep = []
            for ly in pg["layers"]:
                seen[last[ly["id"]]] += 1
                if last[ly["id"]] == "__none__":
                    keep.append(dict(ly, badges=ly["badges"] + ["前の答え: どちらでもない"]))
            if keep:
                pages.append(dict(pg, layers=keep))
                n += len(keep)
    spec = {
        "interview_id": "r3e_rehear_20261206",
        "page_title": "R3e 聞き直し ペン入れ 17頁",
        "question": "この層はペン入れですか(線画・線の書き足し・ベタをまとめて「ペン入れ」と呼びます)",
        "unit": "層(前に「どちらでもない」と答えた層だけ。頁ごとに並べています)",
        "decides": "頁のペン入れの層の組(線画・線の書き足し・ベタを一つのまとまりとして)",
        "note": "線画・線の書き足し・ベタは、ひとまとめに「ペン入れ」を選んでください。描き文字・効果線・資料などは「どちらでもない」。この頁に出ていない層は前の答えのまま(線画・下絵)です",
        "choices": [{"value": "pen", "label": "ペン入れ(線画・線の書き足し・ベタ)"},
                    {"value": "__none__", "label": "どちらでもない(描き文字・効果線・資料など)"},
                    {"value": "__unknown__", "label": "分からない"}],
        "pages": pages,
    }
    json.dump(spec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ok", OUT, len(pages), "頁", n, "層 / 前の答えの内訳", dict(seen))


if __name__ == "__main__":
    main()
