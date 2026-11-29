# -*- coding: utf-8 -*-
"""R2 便R2c(20層、段の4択)の問いの JSON を作る。便R2a と同じ画面(tools/r2a_hearing_questions.py)。

登録: config/prereg_r2_name_ngram_3class_20261117.md 追補4・6(便R2c)(層名・層の分け方・新旧は画面に出さない)
入力: data/census/r2c_stage_20261129/r2c_stage_hearing_table_v2_20261129.csv、
      data/census/r2c_stage_images_20261129/(画・点検の表。行は page_path・layer_id で突き合わせる)
出力: data/census/r2c_stage_20261129/questions.json(追跡しない)。鍵は読まない。
使い方: ./venv/bin/python tools/r2c_hearing_questions.py → interview_server.py <questions.json> --image-root data/census
"""
import csv, glob, io, json, os, sys

sys.path.insert(0, "tools/ui")
from interview_spec import load_questions  # noqa: E402

D = "data/census"
V = D + "/r2c_stage_20261129"
TABLE = V + "/r2c_stage_hearing_table_20261129.csv"
IMG = "r2c_stage_images_20261129"
# 抽出側の納品 deliver_r2c_stage_images_20261129.md が注意を書いた層(画の pos で)
FAINT = {8, 12, 13, 14, 15, 18}
WHITE_MOSTLY = set()
FLAT = {1}
LIGHT_GREY = {2, 9}


def find(name):
    hits = glob.glob("%s/%s/**/%s" % (D, IMG, name), recursive=True)
    assert len(hits) == 1, (name, hits)
    return hits[0]


def checks():
    byp = {}
    for kind in ("check", "frame_check"):
        for r in csv.DictReader(io.open(find("r2c_stage_images_%s_20261129.csv" % kind), encoding="utf-8")):
            byp.setdefault(r["pos"], {}).update({kind + ":" + k: v for k, v in r.items()})
    return {(c["check:page_path"], c["check:layer_id"]): c for c in byp.values()}


def main():
    rows = list(csv.DictReader(io.open(TABLE, encoding="utf-8")))
    ck = checks()
    assert len(ck) == 20 == len(rows)
    items = []
    for r in rows:
        c = ck[(r["page_path"], r["layer_id"])]
        pos = int(c["check:pos"])
        pre = "imr2c_%02d" % pos
        rel = os.path.relpath(os.path.dirname(find(pre + "_layer.png")), D)  # --image-root data/census
        notes = []
        if not (r["self_shown"] == "1" and r["ancestors_shown"] == "1"):
            notes.append("この層は CSP では非表示です(本番の頁には出ていません)。原寸の頁では、この層だけ表示にして描いています")
        if c["frame_check:layer_nonwhite_px"] == "0":
            notes.append("この層は白一色なので、層だけの画は真っ白に見えます。原寸の頁で見てください")
        if pos in WHITE_MOSTLY:
            notes.append("この層は大半が白い塗りです。層だけの画(白に重ねた)では白い部分は見えません。原寸の頁と見比べてください")
        if pos in FLAT:
            notes.append("頁の全部を1色で塗った層です")
        if pos in FAINT:
            notes.append("ごく薄い層です。層だけの画を拡大して見てください")
        if pos in LIGHT_GREY:
            notes.append("明るい灰色の層です")
        f = c["frame_check:asked_shown_frac"]
        if f and float(f) < 0.1:
            notes.append("原寸の頁ではほとんど見えません。層だけの画で見てください")
        items.append({"id": "r2c_%02d" % int(r["row"]), "note": "。".join(notes), "images": [
            {"src": "%s/%s_page.png" % (rel, pre), "caption": "頁(赤枠 = 層の範囲)"},
            {"src": "%s/%s_page_full.png" % (rel, pre), "caption": "原寸の頁(この層を含めて描いた)"},
            {"src": "%s/%s_layer.png" % (rel, pre), "caption": "この層だけ(白に重ねた)", "target": True}]})
    spec = {
        "interview_id": "r2c_stage_20261129",
        "page_title": "R2c 層の段 20",
        "question": "この層は、描く工程のどの段ですか?",
        "unit": "層(印の付いた1枚)",
        "decides": "層の名前から段を当てる決まりが、まだ見ていない層で当たるかを確かめる",
        "choices": [
            {"value": "atari", "label": "あたり", "help": "形や配置をとる、ごく粗い描き"},
            {"value": "shitae", "label": "下絵", "help": "清書の前の下描き"},
            {"value": "line", "label": "線画(清書)", "help": "仕上げの線"},
        ],
        "items": items,
    }
    out = V + "/questions.json"
    json.dump(spec, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    s = load_questions(out)
    print("ok", out, len(s["items"]), "items")
    for it in items:
        if it["note"]:
            print(" ", it["id"], it["note"])


if __name__ == "__main__":
    main()
