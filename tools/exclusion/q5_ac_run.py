"""Q5: AC(CLIP zero-shot)を層の画に当てて CSV に書く(登録 doc/q5_3d_background_trial20_registration_20261116.md)。

当て方は Q4(tools/exclusion/q4_3d_image_score.py、commit 85f003b)と同じ: 透明を白で埋め、
中身(アルファ > 0 かつ RGB 最小 < 250)の外接の長方形に切り詰め、5文のうち陽性の文が最大なら 3D。
何も無い画は切り詰めない。

  q4 : Q4 の100層(IC1 の再現用)→ data/q5/ac_q4_100.csv
  q5 : Q5 の母集団 .clip 978層 → data/q5/ac_q5_978.csv
作者の答えはこの器具では読まない。
"""
import csv, sys, warnings
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

Image.MAX_IMAGE_PIXELS = None
warnings.simplefilter("ignore", Image.DecompressionBombWarning)
PROMPTS = ["a 3D computer graphics rendering of a background scene", "a hand-drawn manga or anime illustration",
           "a photograph", "a screenshot of a computer program or website", "a page of text or a document"]
M = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
IN, OUT = Path("inbox"), Path("data/q5")


def crop_of(path):
    im = Image.open(path).convert("RGBA"); a = np.asarray(im)
    m = (a[..., 3] > 0) & (a[..., :3].min(-1) < 250)
    bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); full = bg.convert("RGB")
    if not m.any():
        return full, 0
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]  # Q4 の np.where(m) と同じ外接の長方形
    return full.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1)), 1


def run(items, out):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(M).to(dev).eval(); proc = CLIPProcessor.from_pretrained(M)
    with open(out, "w", newline="") as f, torch.no_grad():
        w = csv.writer(f); w.writerow(["id", "cropped", "AC", "top", *[f"p{i}" for i in range(5)]])
        for n, (iid, path) in enumerate(items, 1):
            img, cropped = crop_of(path)
            v = proc(text=PROMPTS, images=img, return_tensors="pt", padding=True).to(dev)
            p = model(**v).logits_per_image.softmax(-1)[0].cpu().tolist()
            k = max(range(5), key=lambda i: p[i])
            w.writerow([iid, cropped, int(k == 0), k, *[f"{x:.4f}" for x in p]]); f.flush()
            if n % 50 == 0: print(n, flush=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "q4":
        items = [(f"im50_{i:02d}", IN / "image_material_check50_20261115_layers" / f"im50_{i:02d}_layer.png") for i in range(1, 51)]
        items += [(f"im50b_{i:02d}", IN / "image_material_check50b_20261116_layers" / f"im50b_{i:02d}_layer.png") for i in range(1, 51)]
        run(items, OUT / "ac_q4_100.csv")
    elif which == "q5":
        key = list(csv.DictReader(open(IN / "q5_layer_images_key_20261116.csv")))
        assert len(key) == 978
        run([(r["pos"], IN / "q5_layer_images_20261116" / r["image_layer"]) for r in key], OUT / "ac_q5_978.csv")
