"""Q17(登録 doc/q17_rotate_join_on_new_author_pages_registration_20261123.md)。
Q16 の R(D 0.2・θ 30、器具そのまま)を新しい20頁に当て、聞き取りの表を作る。出力 data/frames/q17_hearing/(追跡しない)"""
import sys, os, json, glob, random, hashlib, shutil
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q16_rotate_join as R, q15_switch as S

IMG = "data/census/q17_new_pages_images_20261123/"; OUT = "data/frames/q17_hearing/"
os.makedirs(OUT + "img", exist_ok=True)
items, log, seen = [], [], {}
for f in sorted(glob.glob(IMG + "q17_*_L*.png")):
    q = os.path.basename(f).split("_L")[0]
    h = hashlib.md5(open(f, "rb").read()).hexdigest()
    if h in seen: print("同じ画素の層:", q, "=", seen[h])
    seen[h] = q
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY); img = np.where(gray < 128, 0, 255).astype(np.uint8)
    sw = Q.stroke_width(img); st = {}; pred = R.arm_R(img, sw, 0.2, 30, st)
    edge4 = sum(1 for m in pred if m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any())
    shutil.copy(IMG + f"{q}_page.png", OUT + f"img/{q}_page.png")
    cv2.imwrite(OUT + f"img/{q}_layer.png", gray); cv2.imwrite(OUT + f"img/{q}_r.png", S.overlay(gray, pred))
    log.append({"q": q, "n": len(pred), "edge4": edge4, **st})
    items.append({"id": f"{q}_r", "images": [
        {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
        {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
        {"id": "pred", "src": f"img/{q}_r.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
random.Random(20261123).shuffle(items)
spec = {"interview_id": "q17_panel_guess_new_pages_20261123", "page_title": "推し量ったコマ Q17",
        "question": "色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?",
        "unit": "推し量ったコマの組(頁に1組)",
        "decides": "切れた枠を補うやり方(長方形は回して重ね、それ以外は端点をつなぐ)が、まだ見ていない頁でも使えるかが決まる",
        "choices": [{"value": "match", "label": "合っている", "help": "コマの数も形も合う"},
                    {"value": "near", "label": "ほぼ合う", "help": "1〜2コマ違う(足りない・余計・つながっている)"},
                    {"value": "wrong", "label": "違う", "help": "3コマ以上違う、または形が大きく違う"},
                    {"value": "not_frame", "label": "この層は枠ではない", "help": "真ん中の層がコマ枠の層ではない"}],
        "items": items}
json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
print("行", len(items))
for r in log: print(r)
