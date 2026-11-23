"""Q21(登録 doc/q21_r2f_no_fragment_rotation_new_pages_registration_20261123.md)。
R2(Q18 固定)と R2f(q20_g.arm_R2f、SIDE_MIN 0.25 固定)を Q20 の17頁に当てる。出力 data/frames/q21_*(追跡しない)
  ic    : IC1(R2 = Q18)・IC2(R2f が R2 の点検を通る)
  build : 推し量り・重ね画・聞き取りの表(行が 20 を超えたら2回に分ける)
  syn   : 合成の点検の組(5回目に開く。報告だけ)
"""
import sys, os, json, glob, random, shutil
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q14_panels as T, q15_switch as S, q18_r2 as M, q20_g as G

IMG = "data/census/q20_new_pages_images_20261124/"; OUT = "data/frames/q21_hearing/"
DUP = {"q20_16": "q20_06", "q20_18": "q20_13", "q20_12": "q20_09"}  # Q20 追補2: 枠の層の画がバイト一致。各組1行(早い番号を残す)
ARMS = {"R2": lambda img, sw: M.arm_R2(img, sw), "R2f": lambda img, sw: G.arm_R2f(img, sw)}
assert G.SIDE_MIN == 0.25 and M.RECT_IN2 == 0.97 and M.MERGE_TAU == 0.5


def ic():
    print("== IC1: R2 の点検(Q18)"); M.ic()
    log = json.load(open("data/frames/q18_hearing/arm_log.json")); want = {r["q"]: r.get("nR2", r["nR"]) for r in log}
    bad = []
    for d, q in M.DEV:
        g, img = M.load_dev(d, q); n = len(M.arm_R2(img, Q.stroke_width(img)))
        if n != want[q]: bad.append((q, n, want[q]))
    print(f"IC1 作者の29頁で R2 のコマの数が Q18 の arm_log と一致: {29 - len(bad)}/29 {bad} → {'合' if not bad else '外れ'}")
    print("== IC2: R2f が R2 の点検を通る")
    orig = M.arm_R2; M.arm_R2 = lambda img, sw, stats=None: G.arm_R2f(img, sw)
    try: M.ic()
    finally: M.arm_R2 = orig
    G.ARM = lambda i, s, st=None: G.arm_R2f(i, s); G.ic()
    print("(Q20 IC2-2 は外れると登録に先に書いた)")


def pred_job(f):
    q = os.path.basename(f).split("_L")[0]
    gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY); img = np.where(gray < 128, 0, 255).astype(np.uint8)
    sw = Q.stroke_width(img)
    return q, gray, {k: f(img, sw) for k, f in ARMS.items()}


def build():
    os.makedirs(OUT + "img", exist_ok=True)
    files = [f for f in sorted(glob.glob(IMG + "q20_*_L*.png")) if os.path.basename(f).split("_L")[0] not in DUP]
    print("頁", len(files), "(同じ画の組を畳んで落とした", len(DUP), "頁:", DUP, ")")
    with Pool(6) as p: res = p.map(pred_job, files)
    rng = random.Random(20261123); items, log = [], []
    for q, gray, pr in res:
        a, b = pr["R2"], pr["R2f"]; same = M.same(a, b)
        edge4 = {k: sum(1 for m in v if m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any()) for k, v in pr.items()}
        shutil.copy(IMG + f"{q}_page.png", OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", gray)
        rows = [("R2", "R2f")] if same else [("R2",), ("R2f",)]
        tags = ["x"] if same else rng.sample(["a", "b"], 2)   # どの腕かは画面に出さない
        for arms, t in zip(rows, tags):
            cv2.imwrite(OUT + f"img/{q}_{t}.png", S.overlay(gray, pr[arms[0]]))
            items.append({"id": f"{q}_{t}", "images": [
                {"id": "page", "src": f"img/{q}_page.png", "caption": "頁の絵"},
                {"id": "layer", "src": f"img/{q}_layer.png", "caption": "枠の層(名前で選んだ層)"},
                {"id": "pred", "src": f"img/{q}_{t}.png", "caption": "推し量ったコマ(番号つき)", "target": True}]})
            log.append({"q": q, "id": f"{q}_{t}", "arms": list(arms), "same": same, "n": len(pr[arms[0]])})
        print(q, "R2", len(a), "R2f", len(b), "同じ" if same else "違う", "四辺に触れる", edge4)
    nd = sum(1 for r in log if not r["same"]) // 2
    print("行", len(items), "/ 推し量りが違う頁", nd, "/ R2f が R2 より少ない頁",
          sum(1 for q, _, pr in res if len(pr["R2f"]) < len(pr["R2"])))
    rng.shuffle(items)
    sessions = [items] if len(items) <= 20 else [items[0::2], items[1::2]]
    for i, its in enumerate(sessions, 1):
        sfx = "" if len(sessions) == 1 else f"_s{i}"
        spec = {"interview_id": f"q21_panel_guess_r2f_20261123{sfx}", "page_title": f"推し量ったコマ Q21{sfx}",
                "question": "色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(同じ頁が2回出ることがあります。それぞれ別のやり方の推し量りです)",
                "unit": "推し量ったコマの組(1行に1組)",
                "decides": "切れた枠を補うやり方の直し(1辺まるごと無い破片を回さない)が、まだ見ていない頁で効くかが決まる",
                "choices": [{"value": "match", "label": "合っている", "help": "コマの数も形も合う"},
                            {"value": "near", "label": "ほぼ合う", "help": "1〜2コマ違う(足りない・余計・つながっている)"},
                            {"value": "wrong", "label": "違う", "help": "3コマ以上違う、または形が大きく違う"},
                            {"value": "not_frame", "label": "この層は枠ではない", "help": "真ん中の層がコマ枠の層ではない"},
                            {"value": "unusable", "label": "この頁の枠は使えない", "help": "鉛筆漫画など、この頁ではコマ枠として使えない"}],
                "items": its}
        json.dump(spec, open(OUT + f"questions{sfx}.json", "w"), ensure_ascii=False, indent=1)
        print(f"表{sfx}: {len(its)} 行")
    json.dump(log, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)


def syn_job(r):
    fr, _, polys = Q.load_page(r); truth = Q.truth_masks(polys, fr.shape); sw = Q.stroke_width(fr); out = []
    for ck in T.CUTS:
        img, _ = T.cut(fr, r["q"], ck)
        if img is None: continue
        row = {"q": r["q"], "cut": ck, "n_true": len(truth)}
        for k, f in ARMS.items():
            p = f(img, sw); row[k] = Q.page_value(truth, p)[0]; row["n_" + k] = len(p)
        out.append(row)
    return out


def syn():
    with Pool(8) as p: rows = [x for ch in p.imap_unordered(syn_job, Q.rows("check")) for x in ch]
    json.dump(rows, open("data/frames/q21_syn_check.json", "w"))
    print("合成の点検の組(5回目に開く。報告だけ)頁", len({r["q"] for r in rows}))
    for k in ARMS:
        meds = [np.median([r[k] for r in rows if r["cut"] == c]) for c in T.CUTS]
        over = sum(r["n_" + k] > r["n_true"] for r in rows if r["cut"] == "d0"); under = sum(r["n_" + k] < r["n_true"] for r in rows if r["cut"] == "d0")
        print(f"{k:4s} 平均 {np.mean(meds):.4f} | " + " / ".join(f"{c} {m:.3f}" for c, m in zip(T.CUTS, meds)) + f" | d0 多い {over} 少ない {under}")


if __name__ == "__main__":
    {"ic": ic, "build": build, "syn": syn}[sys.argv[1]]()
