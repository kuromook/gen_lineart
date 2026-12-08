# -*- coding: utf-8 -*-
"""R3 段1: 頁ごとに「下絵はどの層か・線画はどの層か」を聞く画面の問いの JSON と縮小画を作る。

登録: config/prereg_r3_page_sketch_line_sets_20261130.md(追補1: 候補は raster か vector)
入力: data/census/r3_stage1_20261130/r3_stage1_layers_v2_20261130.csv(候補の層。鍵は読まない)
      data/census/r3_stage1_images_20261130/(画 502枚と点検の表。census 経由)
出力: data/census/r3_stage1_20261130/questions_r3.json
      data/census/r3_stage1_thumbs_20261130/(縮小画。原稿の画素を含むので data/ の下。追跡しない)
画面には層名・名前の当て方・対の id を出さない。層は CSP の層の窓と同じく上から並べる。
使い方: ../lineart/venv/bin/python tools/r3/build_page_hearing.py [s1|s2b1|s2b2](PIL と numpy が要る。便は STAGES)
"""
import csv, glob, io, json, os, sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
D = "data/census"
# 便ごとの置き場。FAINT・LIGHT_GREY は抽出側の納品の注意から写す(画が届いてから足す)
STAGES = {
    "s1": dict(V=D + "/r3_stage1_20261130", LAYERS="r3_stage1_layers_v2_20261130.csv",
               IMG=D + "/r3_stage1_images_20261130", TH=D + "/r3_stage1_thumbs_20261130",
               CHECK="r3_stage1_images_check_20261130.csv", OUT="questions_r3.json",
               PAGES=None, BATCH=None, IID="r3_stage1_20261130", TITLE="R3 頁の下絵と線画 10頁",
               FAINT={("r3_03", "56"), ("r3_03", "60"), ("r3_05", "147"), ("r3_05", "151")},
               LIGHT_GREY={("r3_09", "318")}, WHITE=set()),
    "s2b1": dict(V=D + "/r3_stage2_20261201", LAYERS="r3_stage2_layers_20261201.csv",
                 IMG=D + "/r3_stage2_images_b1_20261202", TH=D + "/r3_stage2_thumbs_b1_20261202",
                 CHECK="r3_stage2_b1_images_check_20261202.csv", OUT="questions_r3_s2b1.json",
                 PAGES="r3_stage2_pages_20261201.csv", BATCH="1", IID="r3_stage2_b1_20261202",
                 TITLE="R3 頁の下絵と線画 段2 1回目 10頁",
                 # 抽出側の納品 deliver_r3_stage2_b1_images_20261202.md の注意
                 FAINT={("r3s2_07", "122")},
                 LIGHT_GREY={("r3s2_04", "43"), ("r3s2_04", "44"), ("r3s2_04", "45"), ("r3s2_04", "46"),
                             ("r3s2_07", "103"), ("r3s2_07", "119"), ("r3s2_07", "131")},
                 WHITE={("r3s2_01", "99"), ("r3s2_06", "459"), ("r3s2_06", "480"), ("r3s2_07", "106")}),
    "s2b2": dict(V=D + "/r3_stage2_20261201", LAYERS="r3_stage2_layers_20261201.csv",
                 IMG=D + "/r3_stage2_images_b2_20261203", TH=D + "/r3_stage2_thumbs_b2_20261203",
                 CHECK="r3_stage2_b2_images_check_20261203.csv", OUT="questions_r3_s2b2.json",
                 PAGES="r3_stage2_pages_20261201.csv", BATCH="2", IID="r3_stage2_b2_20261203",
                 TITLE="R3 頁の下絵と線画 段2 2回目 10頁",
                 # 抽出側の納品 deliver_r3_stage2_b2_images_20261204.md の注意
                 FAINT={("r3s2_14", "124")},
                 LIGHT_GREY={("r3s2_13", "119"), ("r3s2_14", "152"), ("r3s2_14", "129"),
                             ("r3s2_14", "125"), ("r3s2_14", "117")},
                 WHITE={("r3s2_12", "386")}),
    "r3c_b1": dict(V=D + "/r3c_20261204", LAYERS="r3c_layers_20261204.csv",
                   IMG=D + "/r3c_images_b1_20261204", TH=D + "/r3c_thumbs_b1_20261204",
                   CHECK="r3c_b1_images_check_20261204.csv", OUT="questions_r3c_b1.json",
                   PAGES="r3c_pages_20261204.csv", BATCH="1", IID="r3c_b1_20261204",
                   TITLE="R3c 頁の下絵と線画 1回目 10頁", R3C=True,
                   # 抽出側の納品 deliver_r3c_b1_images_20261204.md の注意
                   FAINT={("r3c_02", "367")},
                   LIGHT_GREY={("r3c_02", "427"), ("r3c_02", "347"), ("r3c_02", "428")},
                   WHITE={("r3c_03", "193")}),
    "r3c_b2": dict(V=D + "/r3c_20261204", LAYERS="r3c_layers_20261204.csv",
                   IMG=D + "/r3c_images_b2_20261204", TH=D + "/r3c_thumbs_b2_20261204",
                   CHECK="r3c_b2_images_check_20261204.csv", OUT="questions_r3c_b2.json",
                   PAGES="r3c_pages_20261204.csv", BATCH="2", IID="r3c_b2_20261204",
                   TITLE="R3c 頁の下絵と線画 2回目 10頁", R3C=True,
                   # 抽出側の納品 deliver_r3c_b2_images_20261205.md の注意
                   FAINT={("r3c_15", "124"), ("r3c_20", "271")},
                   LIGHT_GREY={("r3c_15", "117"), ("r3c_15", "125"), ("r3c_15", "129"), ("r3c_15", "152")},
                   WHITE={("r3c_13", "138"), ("r3c_19", "85"), ("r3c_20", "267")}),
    "r3d_b1": dict(V=D + "/r3d_20261205", LAYERS="r3d_layers_20261205.csv",
                   IMG=D + "/r3d_images_b1_20261205", TH=D + "/r3d_thumbs_b1_20261205",
                   CHECK="r3d_b1_images_check_20261205.csv", OUT="questions_r3d_b1.json",
                   PAGES="r3d_pages_20261205.csv", BATCH="1", IID="r3d_b1_20261205",
                   TITLE="R3d 頁の下絵と線画 1回目 9頁", R3C=True,
                   FAINT={("r3d_05", "52")},
                   LIGHT_GREY={("r3d_01", "146"), ("r3d_02", "122"), ("r3d_05", "60"), ("r3d_05", "51"),
                               ("r3d_02", "131"), ("r3d_05", "59"), ("r3d_02", "109"), ("r3d_05", "62")},
                   WHITE=set()),
    "r3d_b2": dict(V=D + "/r3d_20261205", LAYERS="r3d_layers_20261205.csv",
                   IMG=D + "/r3d_images_b2_20261205", TH=D + "/r3d_thumbs_b2_20261205",
                   CHECK="r3d_b2_images_check_20261205.csv", OUT="questions_r3d_b2.json",
                   PAGES="r3d_pages_20261205.csv", BATCH="2", IID="r3d_b2_20261205",
                   TITLE="R3d 頁の下絵と線画 2回目 8頁", R3C=True,
                   FAINT=set(), LIGHT_GREY={("r3d_12", "23")}, WHITE=set()),
    "r3f": dict(V=D + "/r3f_20261208", LAYERS="r3f_layers_20261208.csv",
                IMG=D + "/r3f_images_20261208", TH=D + "/r3f_thumbs_20261208",
                CHECK="r3f_images_check_20261208.csv", OUT="questions_r3f.json",
                PAGES="r3f_pages_20261208.csv", BATCH="1", IID="r3f_20261208",
                TITLE="R3f 頁の下絵と線画 7頁", R3C=True, R3F=True,
                # 抽出側の納品 deliver_r3f_images_stats_20261208.md の注意
                FAINT={("r3f_04", "65")}, LIGHT_GREY={("r3f_04", "69"), ("r3f_04", "66")}, WHITE=set()),

}
THUMB = 360      # 層の縮小画の長辺
PAGE_FIT = 1600  # 頁の表示用の長辺(原寸は拡大で出す)


def find(name):
    hits = glob.glob("%s/**/%s" % (C["IMG"], name), recursive=True)
    assert len(hits) == 1, (name, hits)
    return hits[0]


def min_pool(path, out, side):
    """細い線が縮小で消えないよう、区画の中で最も暗い画素を取る(層の画だけ)"""
    a = np.asarray(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    k = max(1, int(np.ceil(max(h, w) / side)))
    H, W = (h + k - 1) // k * k, (w + k - 1) // k * k
    p = np.full((H, W, 3), 255, np.uint8)
    p[:h, :w] = a
    lum = p.astype(np.uint16).sum(2).reshape(H // k, k, W // k, k).transpose(0, 2, 1, 3).reshape(H // k, W // k, k * k)
    idx = lum.argmin(2)
    blk = p.reshape(H // k, k, W // k, k, 3).transpose(0, 2, 1, 3, 4).reshape(H // k, W // k, k * k, 3)
    small = np.take_along_axis(blk, idx[..., None, None], 2)[:, :, 0]
    Image.fromarray(small).save(out)


def shrink(path, out, side):
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(out)


def rel(p):
    return os.path.relpath(p, D)  # サーバーの --image-root data/census


def main():
    TH, FAINT, LIGHT_GREY = C["TH"], C["FAINT"], C["LIGHT_GREY"]
    OUT = C["V"] + "/" + C["OUT"]
    os.makedirs(TH, exist_ok=True)
    rows = list(csv.DictReader(io.open(C["V"] + "/" + C["LAYERS"], encoding="utf-8")))
    if C["PAGES"]:
        keep = {r["page_id"] for r in csv.DictReader(io.open(C["V"] + "/" + C["PAGES"], encoding="utf-8"))
                if r["batch"] == C["BATCH"]}
        rows = [r for r in rows if r["page_id"] in keep]
    assert C["CHECK"], "点検の表の名前を STAGES に書く(納品が届いてから)"
    ck = {}
    for r in csv.DictReader(io.open(find(C["CHECK"]), encoding="utf-8")):
        ck[(r["kind"], r["page_id"], r["layer_id"] if r["kind"] == "layer" else "")] = r
    pages = sorted({r["page_id"] for r in rows})
    out_pages, n_layers, skipped = [], 0, {}
    for pid in pages:
        c = ck[("page", pid, "")]
        src = find("imr3_%s_page.png" % pid)
        fit = "%s/imr3_%s_page_fit.png" % (TH, pid)
        if not os.path.exists(fit):
            shrink(src, fit, PAGE_FIT)
        cand = [r for r in rows if r["page_id"] == pid and r["candidate"] == "1"]
        for r in rows:
            if r["page_id"] == pid and r["candidate"] != "1":
                skipped[r["not_candidate_reason"]] = skipped.get(r["not_candidate_reason"], 0) + 1
        cand.sort(key=lambda r: -int(r["z_global"]))  # 上の層から(CSP の層の窓と同じ)
        layers = []
        for i, r in enumerate(cand, 1):
            lid = r["layer_id"]
            lc = ck[("layer", pid, lid)]
            st = lc["layer_state"]
            ok = st == "描けた" or (st.startswith("白一色") and (pid, lid) in C["WHITE"]) \
                or (st.startswith("ごく薄い") and (pid, lid) in FAINT)
            assert ok, (pid, lid, st)  # 札の無い状態の層は通さない
            lp = find("imr3_%s_L%s_layer.png" % (pid, lid))
            fp = find("imr3_%s_L%s_frame.png" % (pid, lid))
            lt = "%s/imr3_%s_L%s_layer_th.png" % (TH, pid, lid)
            ft = "%s/imr3_%s_L%s_frame_th.png" % (TH, pid, lid)
            if not os.path.exists(lt):
                min_pool(lp, lt, THUMB)
            if not os.path.exists(ft):
                shrink(fp, ft, THUMB)
            badges = []
            if lc["hidden_self_or_ancestor"] == "1":
                badges.append("非表示(頁の画には出ていない)")
            if (pid, lid) in FAINT:
                badges.append("ごく薄い")
            if (pid, lid) in LIGHT_GREY:
                badges.append("明るい灰")
            if (pid, lid) in C["WHITE"]:
                badges.append("白一色(層だけの画では見えない。範囲は赤枠で)")
            layers.append({"id": "%s:L%s" % (pid, lid), "n": i, "badges": badges,
                           "thumb": rel(lt), "frame_thumb": rel(ft), "layer": rel(lp), "frame": rel(fp)})
        n_layers += len(layers)
        out_pages.append({"id": pid, "page_fit": rel(fit), "page": rel(src), "layers": layers})
    r3c = C.get("R3C", False)  # 登録 R3c: 層は5択・頁ごとの問い・注記の一文
    spec = {
        "interview_id": C["IID"],
        "page_title": C["TITLE"],
        "question": "この頁の下絵はどの層ですか。線画はどの層ですか(どちらも複数可)",
        "unit": "層(頁ごとに、並んだ層の1枚ずつ)",
        "decides": "頁ごとに下絵と線画の層の組を決め、下絵と線画の対を作る",
        "note": ("下絵や線画が2層以上あるときは、合わせて1枚として扱います。下絵だがこの頁の線画の下絵ではない層(別の頁・別の版)は「下絵(この頁の線画の下絵ではない・別の頁や版)」を。線画・下絵・仕上げが1層に結合して見える層があれば、頁の一言欄に書いてください"
                 if r3c else "下絵や線画が2層以上あるときは、合わせて1枚として扱います。別の版(あたりと下絵、描き直しの前後など)があれば、頁の一言欄に書いてください"),
        "choices": [{"value": "sketch", "label": "下絵"}, {"value": "line", "label": "線画"},
                    {"value": "__none__", "label": "どちらでもない"}, {"value": "__unknown__", "label": "分からない"}]
                   + ([{"value": "other_sketch", "label": "下絵(この頁の線画の下絵ではない・別の頁や版)"}] if r3c else []),
        "pages": out_pages,
    }
    if C.get("R3F"):  # 登録 R3f: 1段で7択(線画 = 線画(狭)、ペン入れの中も分ける)
        spec["question"] = "この頁の層は、下絵・線画・線の書き足し・ベタ・どちらでもない のどれですか(複数可)"
        spec["decides"] = "頁ごとに下絵と線画の層の組を決める(線画は線の書き足し・ベタと分ける)"
        spec["note"] = ("線画・線の書き足し・ベタは分けて選んでください。描き文字・効果線・資料などは「どちらでもない」。"
                        "下絵だがこの頁の線画の下絵ではない層(別の頁・別の版)は「下絵(別の頁や版)」を。"
                        "1層に線画とベタなどが混ざっているときは多い方を選び、頁の一言欄に「層 番号: 混ざっている」と書いてください")
        spec["choices"] = [{"value": "sketch", "label": "下絵"}, {"value": "line", "label": "線画"},
                           {"value": "add", "label": "線の書き足し"}, {"value": "beta", "label": "ベタ"},
                           {"value": "__none__", "label": "どちらでもない"},
                           {"value": "__unknown__", "label": "分からない"},
                           {"value": "other_sketch", "label": "下絵(この頁の線画の下絵ではない・別の頁や版)"}]
    if r3c:
        spec["page_question"] = {"suffix": "panels", "label": "この頁の下絵は、どのコマにありますか",
                                 "choices": [{"value": "all", "label": "全部のコマ"}, {"value": "some", "label": "一部のコマだけ"},
                                             {"value": "none", "label": "下絵の層が無い"}]}
    json.dump(spec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ok", OUT, len(out_pages), "pages", n_layers, "layers")
    print("候補でない層(理由別、画面に出さない):", skipped)


if __name__ == "__main__":
    C = STAGES[sys.argv[1] if len(sys.argv) > 1 else "s1"]
    main()
