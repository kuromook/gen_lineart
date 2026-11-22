"""Q12 作者の20頁の聞き取りの問い(登録 doc/q12_frame_layer_id_registration_20261122.md 追補3)。
画は census の届け `data/census/q12_trial20_images_20261122/`。層の名前は出さない(条例)。
**機械の答え(AN・AF1)は先に埋めない** —— どちらかを埋めると、作者の答えがその腕に寄り、C1 の比べ方そのものが傾く。
層は上から順(rank_above_paper の大きい方が上)。出力 data/frames/q12_hearing/questions.json(追跡しない)
"""
import csv, json, hashlib
from collections import defaultdict
IMG = "data/census/q12_trial20_images_20261122/"
CHK = "data/census/q12_trial20_images_check_20261122.csv"
ORD = "outbox/q12_trial20_images_order_20261122.csv"
print("sha256", CHK, hashlib.sha256(open(CHK, "rb").read()).hexdigest()[:16])
rank = {(r["q"], r["layer_id"]): int(r["rank_above_paper"]) for r in csv.DictReader(open(ORD)) if r["kind"] == "layer"}
page, lay = {}, defaultdict(list)
for r in csv.DictReader(open(CHK)):
    if r["status"] != "描いた": raise SystemExit(f"描いていない行: {r['file']}")
    (lay[r["q"]].append(r) if r["kind"] == "layer" else page.__setitem__(r["q"], r))
items = []
for q in sorted(page):
    ls = sorted(lay[q], key=lambda r: -rank[(q, r["layer_id"])])
    ims = [{"id": "page", "src": page[q]["file"], "caption": "頁の絵(見えている層を合わせた絵)", "lead": True}]
    for k, r in enumerate(ls, 1):
        ims.append({"id": "L" + r["layer_id"], "src": r["file"], "pick": True,
                    "caption": f"層 {k}" + ("・非表示" if r["layer_shown_bit0"] == "0" else "")})
    note = f"大きい層だけ {len(ls)} 枚を上から順に並べています(頁の3割以上に描いてある層)。"
    if page[q]["note"]:
        note += "頁の絵はクリスタの見た目と同じではありません(トーンは黒の濃さで平らに塗る等): " + page[q]["note"]
    items.append({"id": q, "images": ims, "note": note})
spec = {
    "interview_id": "q12_frame_layers_20261122", "page_title": "コマ枠の層 Q12",
    "question": "この頁のコマ枠を描いた層はどれですか?(複数選べます。無ければ下の選択肢から)",
    "unit": "頁", "pick_images": True,
    "decides": "枠の層を名前で当てる決まりと、線の形で当てる決まりの、どちらが合っているかを測る(正解の表になる)",
    "choices": [
        {"value": "no_frame", "label": "この頁に枠は無い", "help": "コマ枠の無い頁(扉・一枚絵など)"},
        {"value": "in_picture", "label": "枠は絵と一体", "help": "枠を絵と同じ層に描いている"},
        {"value": "not_shown", "label": "表示した層の中に枠は無い", "help": "枠は在るが、ここに出していない層にある"},
        {"value": "not_finished", "label": "完成原稿でない", "help": "下絵・ラフ・イラストなど"},
    ],
    "items": items,
}
json.dump(spec, open("data/frames/q12_hearing/questions.json", "w"), ensure_ascii=False, indent=1)
print(f"問い {len(items)} / 選べる層 {sum(len(v) for v in lay.values())}")
