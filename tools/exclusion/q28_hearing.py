"""Q28 聞き取りの表: 候補 2頁 + 候補でない 18層 = 20行。層の種類を聞く(重ね画は出さない)。
行の id は中立(q28_r01..)で、候補か否かは arm_log.json にだけ書く。並びは乱数(種 20261124)。
画が揃わなければ止まる(描かずに黙って行を落とさない —— 規律9)。
"""
import os, json, random, shutil, hashlib, sys

OUT = "data/frames/q28_hearing/"
NEG_DIR = "data/census/q22_pages_images_20261124/"
CAND_DIR = "data/census/q28_mixed_candidates_images_20261124/"
CANDS = [("q28_01", [214, 215]), ("q28_02", [38])]
CHOICES = [
    {"value": "frame_only", "label": "枠だけ", "help": "コマ枠の線だけの層"},
    {"value": "integrated", "label": "枠と線画が一体", "help": "枠の層に絵の線画も描かれている"},
    {"value": "mixed", "label": "枠に書き込み・絵が混ざる", "help": "枠の層に書き足し・効果・絵の一部などが混ざる"},
    {"value": "not_frame", "label": "この層は枠ではない", "help": "右の層がコマ枠の層ではない"},
]


def neg_layer(q):
    fs = [f for f in os.listdir(NEG_DIR) if f.startswith(q + "_L")]
    assert len(fs) == 1, (q, fs)
    return fs[0]


def main():
    negs = json.load(open("data/frames/q28_negatives_20261124.json"))
    assert len(negs) == 18
    rows, missing = [], []
    for q, lids in CANDS:
        srcs = [CAND_DIR + f"{q}_page.png"] + [CAND_DIR + f"{q}_L{l}.png" for l in lids]
        missing += [s for s in srcs if not os.path.exists(s)]
        rows.append({"src": q, "kind": "candidate", "page": srcs[0], "layers": srcs[1:]})
    for q in negs:
        rows.append({"src": q, "kind": "negative", "page": NEG_DIR + f"{q}_page.png",
                     "layers": [NEG_DIR + neg_layer(q)]})
    if missing:
        sys.exit("画が無い(止める): " + ", ".join(missing))
    random.Random(20261124).shuffle(rows)
    os.makedirs(OUT + "img", exist_ok=True)
    items = []
    for i, r in enumerate(rows, 1):
        rid = f"q28_r{i:02d}"
        r["id"] = rid
        shutil.copy(r["page"], OUT + f"img/{rid}_page.png")
        imgs = [{"id": "page", "src": f"img/{rid}_page.png", "caption": "頁の絵"}]
        for j, lp in enumerate(r["layers"], 1):
            shutil.copy(lp, OUT + f"img/{rid}_layer{j}.png")
            cap = "枠の層(名前で選んだ層)" if len(r["layers"]) == 1 else f"枠の層 {j}/{len(r['layers'])}(名前で選んだ層 —— この頁は2枚)"
            imgs.append({"id": f"layer{j}", "src": f"img/{rid}_layer{j}.png", "caption": cap, "target": True})
        r["sha256"] = {os.path.basename(p): hashlib.sha256(open(p, "rb").read()).hexdigest()
                       for p in [r["page"]] + r["layers"]}
        items.append({"id": rid, "images": imgs})
    spec = {
        "interview_id": "q28_frame_layer_kind_20261124",
        "page_title": "枠の層の種類 Q28",
        "question": "印を付けた層(コマ枠の層として名前で選んだ層)には、何が描かれていますか?",
        "unit": "層(頁に1行。2枚並ぶ頁は2枚まとめて1つの答え)",
        "decides": "枠の層に線画・書き込みが混ざる層を、層の数えで先に見分けられるかが決まる",
        "choices": CHOICES,
        "items": items,
    }
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    print(f"rows {len(rows)} (candidate {sum(r['kind']=='candidate' for r in rows)}, negative {sum(r['kind']=='negative' for r in rows)})")


if __name__ == "__main__":
    main()
