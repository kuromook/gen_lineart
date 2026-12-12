# -*- coding: utf-8 -*-
"""R4 第1便の聞き取り(登録 config/prereg_r4_shade_vs_face_20261210.md)の問いの JSON を作る。
画は panel-cut の切り出し(PC の木 data/pc17/r4_batch1_crops/、SHA256SUMS で点検)を data/census/r4_20261211/crops/ へ写す
出力: data/census/r4_20261211/questions_r4.json
使い方: ./venv/bin/python tools/r4/build_r4_hearing.py
"""
import argparse, csv, hashlib, json, os, shutil

SRC = "../lineart-panel-cut/data/pc17/r4_batch1_crops"
SUMS_SHA = "fa016d350c29ac4da9aeaf1fdfdb490648e1e5d71ca821655b4ee54183c82734"
LIST = "data/census/r4_20261211/r4_faces_batch1.csv"
LIST_SHA = "1cfeb72258aa07433cb9a0f9db3475e2a1799f19183a131faedac04a37bd73cf"
OUT = "data/census/r4_20261211"
NESTED = {"s01", "s04", "s20"}  # PC の但し書き: コマの表 v2 の入れ子の外側のコマ(既知の形)
KIND = {"トーン": "トーン", "ベタ(塗りつぶし層)": "ベタ"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


B = {1: dict(src=SRC, sums=SUMS_SHA, list=LIST, list_sha=LIST_SHA, held=set()),
     2: dict(src="../lineart-panel-cut/data/pc17/r4_batch2_crops",
             sums="e8b78b01971d9889824ce1df8c615730d5d2b1bbc560ffbb64bae60ea71abbe4",
             list="data/census/r4_20261211/r4_faces_batch2.csv",
             list_sha="d62597a7e12c16c8244ea621ddc4b3d12cc979de3f3a9c1aead65c3a2952ae1d", held={"b2_22", "b2_26"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    c = B[a.batch]
    SRC, SUMS_SHA, LIST, LIST_SHA = c["src"], c["sums"], c["list"], c["list_sha"]
    assert sha(SRC + "/SHA256SUMS") == SUMS_SHA
    assert sha(LIST) == LIST_SHA
    sums = {}
    for l in open(SRC + "/SHA256SUMS"):
        h, n = l.split()
        sums[n.lstrip("*").split("/")[-1]] = h
    os.makedirs(OUT + "/crops", exist_ok=True)
    items = []
    for r in csv.DictReader(open(LIST, encoding="utf-8")):
        i = r["id"]
        ims = []
        for part, cap, tgt in (("face", "原寸: 線は黒・この層の塗りは灰・問う所は薄い青で青の縁・コマの縁は赤", True),
                               ("layer", "原寸: この層だけ(塗りは黒)と問う所の青の縁", False),
                               ("page", "頁全体(縮小): 赤 = コマ、青 = 問う所の外枠", False)):
            n = "%s_%s.png" % (i, part)
            assert sha(SRC + "/" + n) == sums[n], n
            shutil.copyfile(SRC + "/" + n, OUT + "/crops/" + n)
            im = {"src": "crops/" + n, "caption": cap}
            if tgt:
                im["target"] = True
            ims.append(im)
        items.append({"id": i, "version": "r4_b%d" % a.batch, "note": "層の種類: " + KIND[r["fill_kind"]], "images": ims})
    q = {
        "interview_id": "r4_shade_vs_face_20261211" if a.batch == 1 else "r4_shade_vs_face_b%d" % a.batch,
        "page_title": "塗りの所は陰影か面か 30" + ("" if a.batch == 1 else "(第%d便)" % a.batch),
        "question": "青で囲った所の灰(トーン・ベタ)は、何を表していますか?",
        "unit": "青で囲った所 = このコマの中の、1つの層の塗りのひとまとまり",
        "decides": "陰影と面を分ける正解ラベルになる(この便は数を数えるだけで、判定はしない)",
        "choices": [
            {"value": "shade", "label": "陰影", "help": "光の当たらない側・影・立体の陰り"},
            {"value": "face", "label": "面", "help": "物の色・柄・髪や服の地の塗り・背景の地"},
            {"value": "mixed", "label": "両方が混ざっている", "help": "1つの所に陰影と地の塗りが一緒"},
            {"value": "neither", "label": "線・描き文字・効果など", "help": "陰影でも面でもない塗り以外のもの"},
            {"value": "bad_panel", "label": "コマの切り方がおかしい", "help": "青の所がコマで正しく切れていない"},
        ],  # 「分からない」は画面の部品が自動で足す
        "items": items,
    }
    p = OUT + ("/questions_r4.json" if a.batch == 1 else "/questions_r4_b%d.json" % a.batch)
    json.dump(q, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("問い %d・画 %d 枚。入れ子の外側のコマの面(PC の但し書き): %s" % (len(items), 3 * len(items), sorted(NESTED) if a.batch == 1 else "(第1便だけ)"))
    print("保留の頁の面:", sorted(c["held"]))
    print("sha256", p, sha(p))


if __name__ == "__main__":
    main()
