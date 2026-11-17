"""Q7: 作者の聞き取りの問いと画を組む(登録 doc/q7_3d_background_name_rule_trial20_registration_20261117.md)。

出力は data/q7/hearing/(追跡しない): questions.json と img/。
- 順は data/q7/q7_trial20.csv の q(種 20261117 で混ぜた順)。層の名前・腕・セルは画面に出さない
- 頁の画: 抽出側の q7t20_NN_page.png(赤い枠)をそのまま
- 層の画: q5_NNNN_layer.png を、中身(アルファ > 0 かつ RGB 最小 < 250)の外接の長方形に切り詰める(原寸のまま、縮めない)
  層の画は頁全体の大きさで中身が小さいことが多い(中央 1.4%)ため。AC に入れた切り詰めと同じ範囲
"""
import csv, json, shutil, sys, warnings
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from q5_ac_run import crop_of

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)
IN, OUT = Path("inbox"), Path("data/q7/hearing")
(OUT / "img").mkdir(parents=True, exist_ok=True)

rows = sorted(csv.DictReader(open("data/q7/q7_trial20.csv")), key=lambda r: r["q"])
items = []
for r in rows:
    q = r["q"]
    shutil.copy(IN / "q7_trial20_page_images_20261117" / f"{q}_page.png", OUT / "img" / f"{q}_page.png")
    src = IN / "q5_layer_images_20261116" / r["img"]
    full = Image.open(src); cw, ch = full.size
    img, _ = crop_of(src); img.save(OUT / "img" / f"{q}_layer.png")
    frac = img.size[0] * img.size[1] / (cw * ch)
    note = "問う層は頁に比べて小さい範囲です。赤い枠のところを拡大して見てください。" if frac < 0.05 else ""
    print(q, r["cell"], f"範囲 {frac:.3f}", img.size)
    items.append({"id": q, "version": "v1", "note": note, "images": [
        {"src": f"img/{q}_page.png", "caption": "頁(見える状態。赤い枠が問う層の場所)"},
        {"src": f"img/{q}_layer.png", "caption": "問う層だけ(中身の範囲に切り詰めた)", "target": True}]})

spec = {
    "interview_id": "q7_3d_background_trial20_20261117",
    "page_title": "3D背景の試し20(2回目)",
    "question": "印の付いた層は、3D背景(3DCG で作った背景)ですか?",
    "unit": "層",
    "decides": "層の名前で3D背景に印を付けてよいか(作者の判断と9割合うか)が決まる。印を付けるだけで、絵から外す判定ではない",
    "choices": [{"value": "yes", "label": "3D背景", "help": "3DCG で作った背景の層"},
                {"value": "no", "label": "3Dでない", "help": "資料・ラフ・切り出し・模様など、3D背景でない層"}],
    "initial_view": "fit",
    "items": items,
}
json.dump(spec, open(OUT / "questions.json", "w"), ensure_ascii=False, indent=1)
print("書いた", OUT / "questions.json", len(items))
