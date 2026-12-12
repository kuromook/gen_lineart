# -*- coding: utf-8 -*-
"""どれが原稿データかの聞き取りの画面(30組・62頁)。census の依頼
`reply_census_ls_manuscript_version_hearing_images_20261212.md`、材料は census → 抽出側(12-12)。

数を見る前に決めたこと:
  - 1組1問。問い「この組のうち、どれが原稿データ(元のデータ)か」。選択肢 頁a/b/c・どれも同じ・違う頁・分からない。コメント欄は画面の部品が常に出す
  - 組の頁が2つなら c は選ばない、と説明に書く(同点の画面と同じ)
  - **`marks`(画布が小さい・描いた層が少ない)と `stratum` は出さない**(機械の推し。census の頼み・規律13)。路も出さない(頼まれていない)
  - 頁ごとに 画布の px(幅×高さ)・年代札・描いた層の数・合成で塗らなかったもの(抽出側の note)を添える
  - 白紙に近い頁(抽出側の納品の画の sha 3通り)の注は `--blank-note` のときだけ出す(出すかは census がユーザーの承認で聞く)
  - 画の sha が組の中でそろう組(2)は、そう書くだけで先に埋めない(「どれも同じ」は画が同じでもデータが同じとは限らない。埋めるかは census・ユーザーに聞く)
  - 画は写さず `--image-root` でそのまま出す(長辺 2,048)
"""
import argparse
import collections
import csv
import io
import json
import os

SRC = "data/census/manuscript_version_hearing_images_20261212"
IMG = f"{SRC}/manuscript_version_hearing_images_20261212"
OUT = "data/manuscript_version_hearing_screen_20261212"
BLANK_SHA = ("b8ca7cf7", "53db64d4", "5823b35a")  # 抽出側の納品 §白紙に近い14頁
BLANK_NOTE = "この頁のファイルには線がありません(描けなかったのではない。テンプレートのままの頁)"
NOTE_ALL = ("頁の合成画は抽出側が描いたもの。トーンは網点でなく平らな灰、グラデーション・色調補正・ノンブルは塗っていない。"
            "見た目は CLIP STUDIO と違うことがある")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blank-note", action="store_true", help="白紙に近い頁に注を出す")
    a = ap.parse_args()
    rows = collections.defaultdict(list)
    for r in csv.DictReader(io.open(f"{SRC}/manuscript_version_hearing_20261212.csv", encoding="utf-8-sig", newline="")):
        rows[r["item"]].append(r)
    chk = {r["q"]: r for r in csv.DictReader(io.open(f"{SRC}/manuscript_version_hearing_images_check_20261212.csv", encoding="utf-8-sig", newline=""))}
    assert len(rows) == 30 and sum(map(len, rows.values())) == 62 == len(chk)
    items, cnt = [], collections.Counter()
    for item in sorted(rows):
        pages = sorted(rows[item], key=lambda r: r["show"])
        imgs, shas = [], set()
        for r in pages:
            c = chk[f"{item}_{r['show']}"]
            assert c["status"] == "描いた" and c["page_path"] == r["page_path"], c["q"]
            shas.add(c["png_sha256"])
            bits = [f"年代札 {r['year_label']}", f"画布 {c['canvas_w']}×{c['canvas_h']} px", f"描いた層 {r['n_drawn_layers']}"]
            if c["note"]:
                bits.append("塗らなかったもの: " + c["note"])
            blank = c["png_sha256"].startswith(BLANK_SHA)
            cnt["白紙に近い頁"] += blank
            if blank and a.blank_note:
                bits.append(BLANK_NOTE)
            imgs.append({"src": c["file"], "target": True, "caption": f"頁{r['show']}。" + "・".join(bits)})
        note = f"組 {item}。頁 {len(imgs)} 枚" + ("(c は選ばない)" if len(imgs) == 2 else "") + "。" + NOTE_ALL
        if len(shas) == 1:
            note += "。この組の頁の合成画は画素まで同じ"
            cnt["画が同じ組"] += 1
        items.append({"id": item, "version": "", "note": note, "images": imgs})
    spec = {
        "interview_id": "manuscript_version_20261212",
        "page_title": "どれが原稿データかの聞き取り",
        "question": "この組のうち、どれが原稿データ(元のデータ)ですか?",
        "unit": "頁の組(層ではない)。同じ頁と見られるファイルが2〜3つ在る組",
        "decides": "原稿データと答えた頁を使う(画素が合わないのは出力用途による、原則は原稿データ。ユーザー 12-12)",
        "choices": [{"value": "a", "label": "頁a"}, {"value": "b", "label": "頁b"}, {"value": "c", "label": "頁c"},
                    {"value": "same", "label": "どれも同じ", "help": "どれも原稿データとして同じ"},
                    {"value": "different", "label": "違う頁", "help": "同じ頁ではない"}],  # 「分からない」は部品が自動で足す,
        "items": items,
    }
    d = OUT + ("_blanknote" if a.blank_note else "")
    os.makedirs(d, exist_ok=True)
    json.dump(spec, io.open(f"{d}/questions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"問い {len(items)} / 頁 {sum(len(i['images']) for i in items)} / " + " / ".join(f"{k} {v}" for k, v in cnt.items())
          + f" / 白紙の注 {'出す' if a.blank_note else '出さない'} → {d}/questions.json")


if __name__ == "__main__":
    main()
