"""PC16 作者の目視の 20面(登録 doc/pc16_register_faces_in_panels_order3_20261208.md §作者の目視・追補1)。
抽選の母集団 v2: 面積 ≥ 6,000(L の値を目視の単位として借りる)、中身が同じ組の古い方 pc3f_11 を外す(追補2)。
より前 14・2023b 以降 6、seed 20261209。v0 と v1 の母集団の数を両方印字する。
出力(原稿の画素を含むので data/ 配下): data/pc16/check/questions.json と crops/。
"""
import sys, os, csv, json, random, collections
import numpy as np, cv2, duckdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc16_faces as P  # noqa

ROOT = P.ROOT
FACES = os.path.join(ROOT, "data/pc16/pc16_faces_20261208.jsonl")
OUT = os.path.join(ROOT, "data/pc16/check")
SEED, FLOOR = 20261209, 6000
N = {"pre2023b": 14, "2023b+": 6}
SAME_V1 = {"pc3f_07", "pc3f_11"}  # 追補1(使わない、数だけ印字)
SAME_CONTENT = {"pc3f_11"}  # 追補2: 新しい方 pc3f_07 を残し、古い方を外す(ユーザー 12-10)
PAD = 120
KIND_WORD = {"ベタ(塗りつぶし層)": "ベタ(塗りつぶし層)", "トーン": "トーン", "墨の塗り(名前の推しの層)": "墨で塗った層"}


def draw():
    pool0, pool1, poolv1 = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(int)
    for l in open(FACES):
        f = json.loads(l)
        if f["area"] < FLOOR: continue
        pool0[f["era"]].append(f)
        if f["page_id"] not in SAME_CONTENT: pool1[f["era"]].append(f)
        if f["page_id"] not in SAME_V1: poolv1[f["era"]] += 1
    rnd = random.Random(SEED); pick = []
    for era in ("pre2023b", "2023b+"):
        print(f"[{era}] 抽選の母集団 v0(登録どおり){len(pool0[era])} / v1(追補1、2頁とも外す){poolv1[era]} / v2(追補2、古い方 pc3f_11 だけ外す){len(pool1[era])}")
        key = lambda f: (f["page_id"], f["layer"], f["koma"], f["comp"])
        pick += rnd.sample(sorted(pool1[era], key=key), N[era])
    return pick


def line_of(rows):
    H, W = int(rows[0]["canvas_h"]), int(rows[0]["canvas_w"])
    line = np.zeros((H, W), bool)
    for r in rows:
        if r["kind"] == "line" and r["visible_effective"] == "1":
            a = cv2.imread(os.path.join(P.IMG, r["file"]), cv2.IMREAD_UNCHANGED)
            g = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
            line |= (a[..., 3] >= 128) & (g < 128)
    return line


def outline(mask, t):
    k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    return (cv2.dilate(mask.astype(np.uint8), k) > 0) & ~mask


def main():
    os.makedirs(os.path.join(OUT, "crops"), exist_ok=True)
    pick = draw()
    rows = list(csv.DictReader(open(P.CHK, encoding="utf-8-sig")))
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(ROOT, "../census_db/census_panels.duckdb"))
    items, lst = [], []
    by_page = collections.defaultdict(list)
    for i, f in enumerate(pick): by_page[f["page_id"]].append((i, f))
    for pid in sorted(by_page):
        mine = [r for r in rows if r["page_id"] == pid]
        page = [r for r in mine if r["kind"] == "page"][0]
        line = line_of(mine)
        Pn = P.panels_of(c, page["page_path"], collections.Counter())
        comp_img = cv2.imread(os.path.join(P.IMG, page["file"]))
        s = float(page["scale"])
        for i, f in by_page[pid]:
            lr = [r for r in mine if r["kind"] in P.KIND and r["layer_id"] == str(f["layer"])][0]
            M = P._read_fill(os.path.join(P.IMG, lr["file"]), lr["kind"])
            (_k, (y0, y1, x0, x1, Kc)) = Pn[f["koma"]]
            assert [y0, y1, x0, x1] == f["box"]
            n, cl = cv2.connectedComponents((M[y0:y1, x0:x1] & Kc).astype(np.uint8), connectivity=8)
            F = np.zeros(M.shape, bool); F[y0:y1, x0:x1] = cl == f["comp"]
            assert int(F.sum()) == f["area"]
            K = np.zeros(M.shape, bool); K[y0:y1, x0:x1] = Kc
            bx0, by0, bx1, by1 = f["bbox"]
            H, W = M.shape
            cy0, cy1, cx0, cx1 = max(0, by0 - PAD), min(H, by1 + PAD), max(0, bx0 - PAD), min(W, bx1 + PAD)
            sl = (slice(cy0, cy1), slice(cx0, cx1))
            t = max(2, int(round(max(cy1 - cy0, cx1 - cx0) / 800)))
            # 原寸: 線(黒)・この層の塗り(灰)・問う面(薄い青 + 青の縁)・コマの縁(赤)
            im = np.full((cy1 - cy0, cx1 - cx0, 3), 255, np.uint8)
            im[M[sl]] = (190, 190, 190)
            im[F[sl]] = (250, 215, 170)
            im[line[sl]] = (0, 0, 0)
            im[outline(K[sl], t) & ~K[sl]] = (40, 40, 220)
            im[outline(F[sl], t)] = (230, 80, 0)
            # 原寸: この層だけ(塗り = 黒)と問う面の縁
            im2 = np.full_like(im, 255); im2[M[sl]] = (60, 60, 60); im2[outline(F[sl], t)] = (230, 80, 0)
            # 頁の合成画(縮小)に、コマ(赤)と問う面の外枠(青)
            ctx = comp_img.copy()
            cv2.rectangle(ctx, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (40, 40, 220), 3)
            cv2.rectangle(ctx, (int(bx0 * s) - 2, int(by0 * s) - 2), (int(bx1 * s) + 2, int(by1 * s) + 2), (230, 80, 0), 3)
            qid = f"f{i + 1:02d}"
            for name, img in (("page", ctx), ("face", im), ("layer", im2)):
                cv2.imwrite(os.path.join(OUT, "crops", f"{qid}_{name}.png"), img)
            items.append({"id": qid, "version": "pc16_v1", "note": f"層の種類: {KIND_WORD[f['kind']]}",
                          "images": [{"src": f"crops/{qid}_face.png", "caption": "原寸: 線は黒・この層の塗りは灰・問う面は薄い青で青の縁・コマの縁は赤", "target": True},
                                     {"src": f"crops/{qid}_layer.png", "caption": "原寸: この層だけ(塗りは黒)と問う面の青の縁"},
                                     {"src": f"crops/{qid}_page", "caption": "頁全体(縮小): 赤 = コマ、青 = 問う面の外枠"}]})
            items[-1]["images"][2]["src"] += ".png"
            lst.append(dict(id=qid, page_id=pid, era=f["era"], work=f["work"], layer=f["layer"], kind=f["kind"], koma=f["koma"],
                            comp=f["comp"], area=f["area"], bbox=f["bbox"], touches_panel_edge=f["touches_panel_edge"],
                            island_n_panels=f["island_n_panels"], in_line=round(f["in_line"], 4), support=round(f["support"], 4), leak=round(f["leak"], 4)))
            del M, F, K
            print(qid, pid, f["era"], f["work"], f["kind"], "面積", f["area"], flush=True)
        del line, Pn
    items.sort(key=lambda x: x["id"])
    q = {"interview_id": "pc16_faces_in_panels_20261209", "page_title": "コマの中の塗りの面 20",
         "question": "青で囲った所は、このコマの中の塗りの面を1つ、過不足なく切っていますか?",
         "unit": "面(コマの中の、1つの層の塗りのひとまとまり)",
         "decides": "この切り方で面の表を作り、陰影かどうかを調べる側(R)に渡してよいかが決まる",
         "choices": [{"value": "ok", "label": "○ 1つの面を過不足なく", "help": ""},
                     {"value": "merged", "label": "2つ以上の面がつながっている", "help": ""},
                     {"value": "split", "label": "1つの面が割れている", "help": "同じ面の続きが青の外にある"},
                     {"value": "not_fill", "label": "塗りでない所が入る", "help": ""},
                     {"value": "other", "label": "その他", "help": "一言に書いてください"}],
         "items": items}
    json.dump(q, open(os.path.join(OUT, "questions.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "pc16_check_list.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(lst[0])); w.writeheader(); [w.writerow(r) for r in sorted(lst, key=lambda r: r["id"])]
    print("年代:", collections.Counter(r["era"] for r in lst), "/ 種類:", collections.Counter(r["kind"] for r in lst),
          "/ 頁:", len({r["page_id"] for r in lst}), "/ 作品:", collections.Counter(r["work"] for r in lst))


if __name__ == "__main__":
    main()
