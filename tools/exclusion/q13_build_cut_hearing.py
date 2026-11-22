"""Q13 追補6: 作者に削り方を聞く(登録の決まり「作者の頁ではどの削り方が多いかを作者に聞く」)。
材料は Q12 の画(新しい発注なし): 作者が枠の層と答えた層のうち、名前の候補の頁(Q12 の AN+ のセル)10頁。
機械の答えは埋めない。出力 data/frames/q13_cut_hearing/questions.json(追跡しない)"""
import csv, json, os
A = "data/frames/q12_hearing/q12_frame_layers_20261122_answers.jsonl"
IMG = "data/census/q12_trial20_images_20261122/"
draw = {r["n"]: r for r in csv.DictReader(open("data/frames/q12_draw20_20261122.csv"))}
ans = {}
for l in open(A):
    r = json.loads(l); ans[r["item_id"]] = r
items = []
for q in sorted(ans):
    a = ans[q]
    if a["value"] != "__picked__" or not draw[str(int(q.split("_")[1]))]["cell"].startswith("AN+"): continue
    lid = a["picked"][0]
    items.append({"id": q, "images": [
        {"id": "page", "src": f"{q}_page.png", "caption": "頁の絵"},
        {"id": lid, "src": f"{q}_{lid}.png", "caption": "前に「枠の層」と答えた層", "target": True}]})
spec = {
    "interview_id": "q13_frame_cut_kind_20261122", "page_title": "枠の削り方 Q13",
    "question": "この枠の層では、枠はどう削られていますか?(一番多いもの。混ざるときは一言に)",
    "unit": "枠の層(頁に1枚)",
    "decides": "枠からコマを推し量るやり方のうち、どれを作者の頁で試すかが決まる",
    "choices": [
        {"value": "none", "label": "削っていない", "help": "枠はどのコマも閉じている"},
        {"value": "gap", "label": "一部が欠けている", "help": "辺の途中が短く切れている"},
        {"value": "side", "label": "辺がまるごと無い", "help": "断ち切りなどで、コマの辺が1本まるごと無い"},
        {"value": "art", "label": "絵に合わせて消した", "help": "人物や吹き出しが枠の上に出るところを消した"},
        {"value": "mixed", "label": "いくつも混ざる", "help": "どれが混ざるかを一言に"},
    ],
    "items": items,
}
os.makedirs("data/frames/q13_cut_hearing", exist_ok=True)
json.dump(spec, open("data/frames/q13_cut_hearing/questions.json", "w"), ensure_ascii=False, indent=1)
print("問い", len(items), [i["id"] for i in items])
