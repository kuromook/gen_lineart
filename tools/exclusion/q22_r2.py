"""Q22(登録 doc/q22_r2_broaden_name_candidate_pages_registration_20261123.md)。R2(固定)を146頁に当てる。
  ic    : IC1(Q18 IC・29頁・Q21 の17頁)・IC2(画の形)
  run   : 146頁の推し量り・一体の候補・同じ画の層・0コマ → data/frames/q22_run/(追跡しない)
  build : 聞く20頁の聞き取りの表 → data/frames/q22_hearing/
"""
import sys, os, json, csv, glob, hashlib, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q15_switch as S, q18_r2 as M

IMG = "data/census/q22_pages_images_20261124/"; RUN = "data/frames/q22_run/"; OUT = "data/frames/q22_hearing/"
POP = {r["q"]: r for r in csv.DictReader(open("data/frames/q22_pop_20261124.csv"))}


def flag(pred):
    """一体の候補(登録で先に書いた決まり): 区画 ≥ 15、または外接矩形を 80% 以上埋めない区画が半分以上"""
    nr = 0
    for m in pred:
        ys, xs = np.nonzero(m); nr += m.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) < 0.8
    return bool(len(pred) >= 15 or (len(pred) > 0 and nr >= len(pred) / 2)), int(nr)


def ic():
    M.ic()
    want = {r["q"]: r.get("nR2", r["nR"]) for r in json.load(open("data/frames/q18_hearing/arm_log.json"))}
    bad = [q for d, q in M.DEV if len(M.arm_R2(*(lambda g, i: (i, Q.stroke_width(i)))(*M.load_dev(d, q)))) != want[q]]
    print(f"IC1 作者の29頁 R2 のコマの数 = Q18: {29 - len(bad)}/29 {bad}")
    w21 = {r["q"]: r["n"] for r in json.load(open("data/frames/q21_hearing/arm_log.json")) if "R2" in r["arms"]}
    bad = []
    for q, n in w21.items():
        g = cv2.imread(f"data/frames/q21_hearing/img/{q}_layer.png", 0); img = np.where(g < 128, 0, 255).astype(np.uint8)
        if len(M.arm_R2(img, Q.stroke_width(img))) != n: bad.append(q)
    print(f"IC1 Q21 の17頁 R2 のコマの数 = Q21: {len(w21) - len(bad)}/{len(w21)} {bad}")
    bad = []
    for q in POP:
        lp = glob.glob(IMG + f"{q}_L*.png"); pg = cv2.imread(IMG + f"{q}_page.png"); la = cv2.imread(lp[0]) if len(lp) == 1 else None
        if la is None or la.ndim != 3 or la.shape != pg.shape: bad.append(q); continue
        if np.median(la) < 250: bad.append(q)
    print(f"IC2 層の画 1枚・3ch・頁と同じ大きさ・白地: {len(POP) - len(bad)}/{len(POP)} {bad}")


def job(q):
    f = glob.glob(IMG + f"{q}_L*.png")[0]
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY); img = np.where(gray < 128, 0, 255).astype(np.uint8)
    pred = M.arm_R2(img, Q.stroke_width(img)); fl, nr = flag(pred)
    edge4 = sum(1 for m in pred if m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any())
    cv2.imwrite(RUN + f"{q}_r2.png", S.overlay(gray, pred))
    np.save(RUN + f"{q}_r2_labels.npy", sum((i + 1) * m.astype(np.int16) for i, m in enumerate(pred)) if pred else np.zeros(gray.shape, np.int16))
    return {"q": q, "n": len(pred), "flag": fl, "n_nonrect": nr, "edge4": edge4, "layer_md5": hashlib.md5(open(f, "rb").read()).hexdigest(),
            "drawn_frac": round(float((gray < 250).mean()), 4)}


def run():
    os.makedirs(RUN, exist_ok=True)
    with Pool(8) as p: log = p.map(job, sorted(POP))
    json.dump(log, open(RUN + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    seen = {}; dup = []
    for r in log:
        if r["layer_md5"] in seen: dup.append((r["q"], seen[r["layer_md5"]]))
        else: seen[r["layer_md5"]] = r["q"]
    print("頁", len(log), "/ 同じ画の層の組", len(dup), dup)
    print("0コマの頁", [r["q"] for r in log if r["n"] == 0])
    print("四辺に触れる区画のある頁", [r["q"] for r in log if r["edge4"]])
    print("一体の候補", sum(r["flag"] for r in log), [r["q"] for r in log if r["flag"]])
    print("層の描いた画素が 30% を超える頁", [(r["q"], r["drawn_frac"]) for r in log if r["drawn_frac"] > 0.3])
    by = {}
    for r in log: y = POP[r["q"]]["year_label"]; by.setdefault(y, [0, 0, 0]); by[y][0] += 1; by[y][1] += r["flag"]; by[y][2] += r["n"] == 0
    print("札ごと 頁 / 一体の候補 / 0コマ:", by)
    print("コマの数の分布:", np.bincount([min(r["n"], 20) for r in log]).tolist())


def build():
    os.makedirs(OUT + "img", exist_ok=True); log = {r["q"]: r for r in json.load(open(RUN + "arm_log.json"))}
    items = []; first = {}
    for q in sorted(log): first.setdefault(log[q]["layer_md5"], q)
    hear = sorted({first[log[q]["layer_md5"]] for q, r in POP.items() if r["hear"] == "1"})  # 同じ画の層は早い方の1行(追補3)
    print("聞く頁", sum(r["hear"] == "1" for r in POP.values()), "→ 同じ画の層を畳んで", len(hear))
    for q in hear:
        r = POP[q]
        f = glob.glob(IMG + f"{q}_L*.png")[0]
        shutil.copy(IMG + f"{q}_page.png", OUT + f"img/{q}_page.png")
        cv2.imwrite(OUT + f"img/{q}_layer.png", cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY))
        shutil.copy(RUN + f"{q}_r2.png", OUT + f"img/{q}_r2.png")
        items.append({"id": q, "images": [
            {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
            {"id": "pred", "src": f"img/{q}_r2.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
        print(q, r["year_label"], "コマ", log[q]["n"], "一体の候補" if log[q]["flag"] else "")
    random.Random(20261123).shuffle(items)
    spec = {"interview_id": "q22_panel_guess_r2_broaden_20261124", "page_title": "推し量ったコマ Q22",
            "question": "色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?",
            "unit": "推し量ったコマの組(頁に1組)",
            "decides": "切れた枠を補うやり方 R2 を、名前の候補の頁全体(146頁)に広げてよいかが決まる",
            "choices": [{"value": "match", "label": "合っている", "help": "コマの数も形も合う"},
                        {"value": "near", "label": "ほぼ合う", "help": "1〜2コマ違う(足りない・余計・つながっている)"},
                        {"value": "wrong", "label": "違う", "help": "3コマ以上違う、または形が大きく違う"},
                        {"value": "not_frame", "label": "この層は枠ではない", "help": "真ん中の層がコマ枠の層ではない"},
                        {"value": "integrated", "label": "この層はコマ枠と線画が一体", "help": "枠の層に絵の線も描かれている"},
                        {"value": "unusable", "label": "この頁の枠は使えない", "help": "鉛筆漫画など、この頁ではコマ枠として使えない"}],
            "items": items}
    json.dump(spec, open(OUT + "questions.json", "w"), ensure_ascii=False, indent=1)
    print("行", len(items))


if __name__ == "__main__":
    {"ic": ic, "run": run, "build": build}[sys.argv[1]]()
