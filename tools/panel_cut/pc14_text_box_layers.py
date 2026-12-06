"""PC14(登録 doc/pc14_register_text_box_layers_20261206.md)。
規則: フォルダーでない層・名前 ^コマ\\s*\\d+$・親フォルダーの名前が text → 字の箱の層。
作者への 20層のシート(頁 / 層を赤 / 層だけ + 区画を青で番号)を作り、落とした層を理由別に印字する。
"""
import sys, os, json, csv, random, collections
import numpy as np, cv2, duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "../lineart-layer-exclusion/tools/exclusion"))
import q13_panels as Q, q18_r2 as M  # noqa

IMG = os.path.join(ROOT, "data/census/pc4_frame_layers_20261206/pc_order4_frame_layers_images_20261206/")
PC13 = os.path.join(ROOT, "data/pc13/pc13_r5_vs_vector_20261206.jsonl")
SEEN = os.path.join(ROOT, "results/pc13_koma2_layers_20261206/pc13_koma2_list.csv")
OUT = os.path.join(ROOT, "results/pc14_text_box_layers_20261206/")
SEED, N = 20261207, 20


def rule_counts():
    c = duckdb.connect(os.path.join(ROOT, "../census_db/manuscripts.duckdb"), read_only=True)
    q = """select l.page_path, l.layer_id, vk.v_layer_kind from layers l join layers pa on pa.page_path=l.page_path and pa.layer_id=l.parent_id
           left join v_layer_kind vk on vk.page_path=l.page_path and vk.layer_id=l.layer_id
           where regexp_matches(l.name,'^コマ\\s*\\d+$') and pa.name='text'"""
    rows = c.execute(q).fetchall()
    print("規則の名前と置き場に当たる層(フォルダーを含む)", len(rows), collections.Counter(r[2] for r in rows))
    other = c.execute("""select coalesce(vk.v_layer_kind,'?'), case when regexp_matches(l.name,'^コマ\\s*\\d+$') then 'コマN' else 'other_name' end, count(*)
           from layers l join layers pa on pa.page_path=l.page_path and pa.layer_id=l.parent_id
           left join v_layer_kind vk on vk.page_path=l.page_path and vk.layer_id=l.layer_id
           where pa.name='text' group by all order by 3 desc""").fetchall()
    print("text フォルダーの直下の層(種類 × 名前):", other)


def main():
    os.makedirs(OUT, exist_ok=True)
    try: rule_counts()
    except Exception as e: print("rule_counts 失敗:", e)
    rs = [json.loads(l) for l in open(PC13)]
    seen = {r["req_id"] for r in csv.DictReader(open(SEEN))}
    seen_md5 = {r["layer_md5"] for r in rs if r["req_id"] in seen}
    drop = collections.Counter(); pool = []
    for r in rs:
        if r["era"] != "2023b+": drop["pre2023b"] += 1; continue
        if r["req_id"] in seen: drop["author_seen_pc13"] += 1; continue
        if r["layer_md5"] in seen_md5: drop["same_image_as_author_seen"] += 1; continue
        if not r["dup_first"]: drop["same_image_group_not_first"] += 1; continue
        if r["hidden_layer"]: drop["hidden_layer"] += 1; continue
        pool.append(r)
    print("落とした層:", dict(drop), "/ 残る", len(pool))
    random.seed(SEED); pick = sorted(random.sample(pool, N), key=lambda r: r["req_id"])
    print("引いた 20層:", collections.Counter((r["kind"], r["work"]) for r in pick))
    
    with open(OUT + "pc14_list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["no", "req_id", "page_path", "layer_id", "kind", "work", "n_boxes", "sheet"])
        for i, r in enumerate(pick, 1):
            q = r["req_id"]
            g = cv2.imread(IMG + f"{q}_L{r['layer_id']}.png", 0); pg = cv2.imread(IMG + q + "_page.png")
            img = np.where(g < 128, 0, 255).astype(np.uint8); sw = Q.stroke_width(img)
            regs = M.regions(img < 128, sw)
            ink = cv2.dilate((g < 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            a = pg.copy(); a[ink] = (0, 0, 255)
            b = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            for j, m in enumerate(regs, 1):
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(b, cs, -1, (255, 0, 0), 4)
                x, y, ww, hh = cv2.boundingRect(cs[0])
                cv2.putText(b, str(j), (x + 8, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 0, 0), 4)
            sep = np.full((g.shape[0], 24, 3), 128, np.uint8)
            im = np.hstack([pg, sep, a, sep, b])
            W = pg.shape[1]
            for x, t in ((10, "page"), (W + 34, "layer in red"), (2 * W + 58, "layer only + boxes (blue)")):
                cv2.putText(im, t, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 128, 0), 3)
            cv2.putText(im, f"#{i}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 128, 0), 4)
            fn = f"pc14_{i:02d}.png"; cv2.imwrite(OUT + fn, im)
            w.writerow([i, q, r["page_path"], r["layer_id"], r["kind"], r["work"], len(regs), fn])
            print(i, q, r["kind"], r["work"], "区画", len(regs))


if __name__ == "__main__":
    main()
