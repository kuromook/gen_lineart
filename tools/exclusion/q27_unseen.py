"""Q27(登録 doc/q27_r5_r6_unseen_q22_pages_registration_20261124.md)。作者がまだ見ていない Q22 の頁で R2/R5/R6 の聞き取りの表を作る。
  build : IC1 と表 → data/frames/q27_hearing/
"""
import sys, os, json, glob, random, shutil
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import q13_panels as Q, q15_switch as S, q18_r2 as M, q25_r5 as R5, q26_r6 as R6

IMG = "data/census/q22_pages_images_20261124/"; OUT = "data/frames/q27_hearing/"


def build():
    cnt = {r[0]: r for r in json.load(open("data/frames/q26_unseen_count.json"))}
    pages = [q for q, r in cnt.items() if r[4] or r[5]]
    os.makedirs(OUT + "img", exist_ok=True); rows = []; bad = []; rng = random.Random(20261124)
    for q in sorted(pages):
        f = glob.glob(IMG + f"{q}_L*.png")[0]
        g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY); img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img)
        p2 = M.arm_R2(img, sw); p5 = R5.arm_R5(img, sw); p6 = R6.arm_R6(img, sw)
        if (len(p2), len(p5), len(p6)) != tuple(cnt[q][1:4]): bad.append(q)
        shutil.copy(IMG + f"{q}_page.png", OUT + f"img/{q}_page.png"); cv2.imwrite(OUT + f"img/{q}_layer.png", g)
        groups = []  # (腕の組, 推し量り)
        for arm, p in (("R2", p2), ("R5", p5), ("R6", p6)):
            for gr in groups:
                if M.same(gr[1], p): gr[0].append(arm); break
            else: groups.append([[arm], p])
        tags = rng.sample(["a", "b", "c"], len(groups))
        for (arms, p), t in zip(groups, tags):
            cv2.imwrite(OUT + f"img/{q}_{t}.png", S.overlay(g, p))
            edge4 = sum(1 for m in p if m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any())
            rows.append({"q": q, "id": f"{q}_{t}", "arms": arms, "n": len(p), "edge4": edge4})
        print(q, [(r["arms"], r["n"]) for r in rows if r["q"] == q])
    print("IC1 コマの数が Q26 の数えと一致:", len(pages) - len(bad), "/", len(pages), bad)
    print("四辺に触れる区画のある行:", [r["id"] for r in rows if r["edge4"]])
    json.dump(rows, open(OUT + "arm_log.json", "w"), ensure_ascii=False, indent=1)
    # 同じ頁の2行は別の回へ
    rng.shuffle(pages); s1, s2 = [], []
    for i, q in enumerate(pages):
        rs = [r for r in rows if r["q"] == q]; rng.shuffle(rs)
        (s1 if i % 2 == 0 else s2).append(rs[0]); (s2 if i % 2 == 0 else s1).extend(rs[1:])
    for sfx, its in (("_s1", s1), ("_s2", s2)):
        rng.shuffle(its)
        items = [{"id": r["id"], "images": [
            {"id": "page", "src": f"img/{r['q']}_page.png", "caption": "頁の絵"},
            {"id": "layer", "src": f"img/{r['q']}_layer.png", "caption": "枠の層(名前で選んだ層)"},
            {"id": "pred", "src": f"img/{r['id']}.png", "caption": "推し量ったコマ(番号つき)", "target": True}]} for r in its]
        spec = json.load(open("data/frames/q22_hearing/questions.json"))
        spec.update(interview_id=f"q27_panel_guess_unseen_20261124{sfx}", page_title=f"推し量ったコマ Q27{sfx}",
                    question="色で塗った「推し量ったコマ」は、この頁の本当のコマと合っていますか?(同じ頁が2つの回に分かれて出ます。それぞれ別のやり方です)",
                    decides="これまでの直し(回す破片の選び方・途切れた区切り線)が、まだ見ていない頁でも効くかが決まる", items=items)
        json.dump(spec, open(OUT + f"questions{sfx}.json", "w"), ensure_ascii=False, indent=1)
        print(f"表{sfx}: {len(items)} 行")


if __name__ == "__main__":
    build()
