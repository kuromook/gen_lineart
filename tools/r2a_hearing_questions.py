# -*- coding: utf-8 -*-
"""R2 便R2a(v2、20層、段の4択)の問いの JSON を作る。R4 の画面と同じ形(tools/r4_hearing_questions.py)。

登録: config/prereg_r2_name_ngram_3class_20261117.md 追補1〜3(層名・層の分け方は画面に出さない)
入力: data/census/r2a_stage_v2_20261128/(表 v2・行→画の対応)、r2a_stage_images_20261128/・r2a2_stage_images_20261128/
出力: data/census/r2a_stage_v2_20261128/questions.json(追跡しない)。鍵は読まない。
使い方: ./venv/bin/python tools/r2a_hearing_questions.py → interview_server.py <questions.json> --image-root data/census
"""
import csv, io, json, os, sys

sys.path.insert(0, "tools/ui")
from interview_spec import load_questions  # noqa: E402

D = "data/census"
V2 = D + "/r2a_stage_v2_20261128"
TABLE = V2 + "/r2a_stage_hearing_table_v2_20261128.csv"
MAP = V2 + "/r2a_stage_image_map_v2_complete_20261129.csv"
# 抽出側の納品が「注記を」と書いた層(画の名前で。deliver_r2a2_stage_images_20261129.md)
FAINT = {"imr2a2_01", "imr2a2_12"}
FLAT = {"imr2a2_18"}


def checks(folder):
    pre = folder.replace("_images_", "_images_")
    out = {}
    for kind in ("check", "frame_check"):
        p = "%s/%s/%s" % (D, folder, folder.replace("stage_images", "stage_images_" + kind) + ".csv")
        for r in csv.DictReader(io.open(p, encoding="utf-8")):
            out.setdefault(r["pos"], {}).update({kind + ":" + k: v for k, v in r.items()})
    return out


def main():
    rows = list(csv.DictReader(io.open(TABLE, encoding="utf-8")))
    mp = {r["row"]: r for r in csv.DictReader(io.open(MAP, encoding="utf-8"))}
    ck = {f: checks(f) for f in {m["folder"] for m in mp.values()}}
    items = []
    for r in rows:
        m = mp[r["row"]]; pre = m["image_prefix"]; pos = str(int(pre.split("_")[-1]))
        c = ck[m["folder"]][pos]
        assert (c["check:page_path"], c["check:layer_id"]) == (r["page_path"], r["layer_id"]), r["row"]
        rel = m["folder"] + "/" + m["folder"]  # --image-root data/census
        notes = []
        if not (r["self_shown"] == "1" and r["ancestors_shown"] == "1"):
            notes.append("この層は CSP では非表示です(本番の頁には出ていません)。原寸の頁では、この層だけ表示にして描いています")
        if c["frame_check:layer_nonwhite_px"] == "0":
            notes.append("この層は白一色なので、層だけの画は真っ白に見えます。原寸の頁で見てください")
        if pre in FAINT:
            notes.append("ごく薄い層です。層だけの画を拡大して見てください")
        if pre in FLAT:
            notes.append("頁の全部を1色で塗った層です")
        f = c["frame_check:asked_shown_frac"]
        if f and float(f) < 0.1:
            notes.append("原寸の頁ではほとんど見えません。層だけの画で見てください")
        items.append({"id": "r2a_%02d" % int(r["row"]), "note": "。".join(notes), "images": [
            {"src": "%s/%s_page.png" % (rel, pre), "caption": "頁(赤枠 = 層の範囲)"},
            {"src": "%s/%s_page_full.png" % (rel, pre), "caption": "原寸の頁(この層を含めて描いた)"},
            {"src": "%s/%s_layer.png" % (rel, pre), "caption": "この層だけ(白に重ねた)", "target": True}]})
    spec = {
        "interview_id": "r2a_stage_20261129",
        "page_title": "R2a 層の段 20",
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
    out = V2 + "/questions.json"
    json.dump(spec, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    s = load_questions(out)
    print("ok", out, len(s["items"]), "items")
    for it in items:
        if it["note"]:
            print(" ", it["id"], it["note"])


if __name__ == "__main__":
    main()
