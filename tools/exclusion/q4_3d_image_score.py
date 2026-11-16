"""Q4: 取り込んだ画像の層を色の画像だけで「3D背景」と見分けられるか(登録 doc/q4_3d_background_image_registration_20261116.md)。

腕: A0 / A1 / AN 名前(ASCII だけ)/ AB 祖先に BG / AC CLIP zero-shot / AV Claude の目(data/q4/av_answers.csv、先に書いたもの)。
正解 = 作者の一言に「3D」か「３D」。便ごとに読む。主は第2便。
"""
import csv, hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

IN = Path("inbox"); OUT = Path("data/q4")
BUN = {"im50_": ("第1便", "data/bg3d/image_material_check50_answers_v2_20261115.jsonl", IN/"image_material_check50_20261115_layers"),
       "im50b_": ("第2便", "inbox/image_material_check50b_answers_20261116.jsonl", IN/"image_material_check50b_20261116_layers")}
PROMPTS = ["a 3D computer graphics rendering of a background scene", "a hand-drawn manga or anime illustration",
           "a photograph", "a screenshot of a computer program or website", "a page of text or a document"]

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
print(f"sha256 名前の表 {sha(IN/'image_material_check100_names_20261116.csv')}(census 申告 e98ad5771f901418)")

# ---- 正解
items = {}
for pre, (bun, ans, imgdir) in BUN.items():
    print(f"sha256 答え {bun} {sha(ans)}")
    last = {}
    for l in open(ans):
        d = json.loads(l); last[d["item_id"]] = d
    for iid, d in last.items():
        com = d.get("comment") or ""
        items[iid] = dict(bun=bun, value=d["value"], com=com, y=("3D" in com or "３D" in com), img=imgdir/f"{iid}_layer.png")
pos = Counter(x["bun"] for x in items.values() if x["y"])
print("## IC1 正解の数:", dict(pos), "(E の数え 第1便 7 / 第2便 10)")
if pos != Counter({"第1便": 7, "第2便": 10}): sys.exit("正解の数が E の数えと違う。止まる(登録)")

# ---- 名前・祖先
for r in csv.DictReader(open(IN/"image_material_check100_names_20261116.csv")):
    x = items[r["item_id"]]
    x["AN"] = all(ord(c) < 128 for c in r["layer_name"])
    x["AB"] = "bg" in r["ancestors"].lower()
    x["year"] = r["page_path"].split("\\")[2]; x["unit"] = "/".join(r["page_path"].split("\\")[2:4])
assert all("AN" in x for x in items.values())

# ---- AV(先に書いた答え)
key = {r["blind"]: r["item_id"] for r in csv.DictReader(open(OUT/"blind_key.csv"))}
for r in csv.DictReader(open(OUT/"av_answers.csv")):
    items[key[r["blind"]]]["AV"] = r["answer"] == "はい"
assert all("AV" in x for x in items.values())
print(f"sha256 AV の答え {sha(OUT/'av_answers.csv')}")

# ---- AC
import torch, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
Image.MAX_IMAGE_PIXELS = None
M = "laion/CLIP-ViT-L-14-laion2B-s32B-b82K"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(M).to(dev).eval(); proc = CLIPProcessor.from_pretrained(M)
with torch.no_grad():
    t = proc(text=PROMPTS, return_tensors="pt", padding=True).to(dev)
    tf = model.get_text_features(**t); tf = tf / tf.norm(dim=-1, keepdim=True)
    for iid, x in sorted(items.items()):
        im = Image.open(x["img"]).convert("RGBA"); a = np.asarray(im)
        m = (a[..., 3] > 0) & (a[..., :3].min(-1) < 250)
        bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im); full = bg.convert("RGB")
        crop = full
        if m.any():
            ys, xs = np.where(m); crop = full.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        for tag, img in (("AC", crop), ("AC全面", full)):  # 追補1: 切り詰めた版が主、本体のまま(全面)も並べる
            v = proc(images=img, return_tensors="pt").to(dev)
            f = model.get_image_features(**v); f = f / f.norm(dim=-1, keepdim=True)
            p = (100 * f @ tf.T).softmax(-1)[0].cpu().tolist()
            k = max(range(5), key=lambda i: p[i])
            x[tag] = k == 0; x[tag + "p"] = p; x[tag + "lab"] = k
x41, x49 = items["im50b_41"], items["im50b_49"]
print(f"## IC2 41・49 行(同じバイト): sha {sha(x41['img'])} / {sha(x49['img'])}  AC {int(x41['AC'])}/{int(x49['AC'])}  AV {int(x41['AV'])}/{int(x49['AV'])}")
x12 = items["im50b_12"]
print(f"## IC2・NC2 12行(白一色): AC {int(x12['AC'])}(最大の文 {x12['AClab']})/ AV {int(x12['AV'])}")

ARMS = ["A0", "A1", "AN", "AB", "AC", "AC全面", "AV"]
for x in items.values(): x["A0"] = False; x["A1"] = True
def tab(rs, a):
    fn = sum(x["y"] and not x[a] for x in rs); fp = sum(x[a] and not x["y"] for x in rs); return fn + fp, fn, fp
print("\n## 主の値: 誤り(取りこぼし / 誤検出)。便ごと。主は第2便(AN・AB も標本外)")
for bun in ("第1便", "第2便"):
    rs = [x for x in items.values() if x["bun"] == bun]
    print(f"  {bun}(陽性 {sum(x['y'] for x in rs)} / 陰性 {sum(not x['y'] for x in rs)})" + ("  ※AN・AB は標本内" if bun == "第1便" else ""))
    for a in ARMS:
        e, fn, fp = tab(rs, a); print(f"    {a}: 誤り {e}(取りこぼし {fn} / 誤検出 {fp})")
rs = [x for x in items.values() if x["bun"] == "第2便"]
print("\n## C1・C2(第2便)")
for a in ("AC", "AC全面", "AV"):
    e = tab(rs, a)[0]; eb = min(tab(rs, "AN")[0], tab(rs, "AB")[0])
    win = sum(x[a] == x["y"] and x["AN"] != x["y"] and x["AB"] != x["y"] for x in rs)
    v = "満たす" if e < eb and win >= 1 else ("判定保留(等しい)" if e == eb else "満たさない")
    print(f"  {a}: 誤り {e} / min(AN, AB) {eb} / {a} だけ正しく AN・AB が両方誤る行 {win} → {v}")
print("\n## NC1 正解の混ぜ替え(種 20261116)")
ys = [x["y"] for x in rs]; random.Random(20261116).shuffle(ys)
for a in ("AC", "AV"): print(f"  {a}: 混ぜた正解に対する誤り {sum(x[a] != y for x, y in zip(rs, ys))}(A0 {sum(ys)})")
print("\n## NC3 作者が「資料」と答えた層で「3D」と言った数(両便)")
for a in ("AC", "AV"):
    s = [x for x in items.values() if x["value"] not in ("picture", "part", "絵の一部") and not x["y"]]
    print(f"  {a}: " + str(Counter((x["value"], x[a]) for x in items.values() if not x["y"])))
print("\n## 行ごと(陽性か AC・AV のどれかが言った行)")
for iid, x in sorted(items.items()):
    if x["y"] or x["AC"] or x["AV"] or x["AN"] or x["AB"]:
        print(f"  {iid} {x['year']} 正解 {int(x['y'])} 答え {x['value']} 一言 {x['com'][:20]!r} | AN {int(x['AN'])} AB {int(x['AB'])} AC {int(x['AC'])}(p3D {x['ACp'][0]:.2f}, 最大 {x['AClab']}) AV {int(x['AV'])}")
print("\n## 札ごと(第2便、陽性 / 行 / AC 誤り / AV 誤り)")
for y in sorted({x["year"] for x in rs}):
    r2 = [x for x in rs if x["year"] == y]
    print(f"  {y}: {sum(x['y'] for x in r2)} / {len(r2)} / {tab(r2,'AC')[0]} / {tab(r2,'AV')[0]}")
