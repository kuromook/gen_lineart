"""モノローグの枠の表 v1(PC14 の「届いたら」: 登録 doc/pc14_register_text_box_layers_20261206.md)。
規則: フォルダーでない層・名前 ^コマ\\s*\\d+$・直の親フォルダーの名前 text、2023b 以降(作者が確かめた年代)。
枠 = 層の画(墨 < 128)の閉じた白い区画(q18_r2.regions、PC14 と同じ当て方、値を動かさない)。
1行1枠。how = text_box_layer。
area = 層の画の区画の画素数 / scale^2(換算の値。原寸で数えた値ではない)。
layer_image_md5 = 灰色で読んだ画素の配列の md5(ファイルのバイトの md5 ではない)。panels_v2 とは別の表。座標は原寸(層の画の座標 / scale)。
"""
import sys, os, csv, json, glob, hashlib, collections
import numpy as np, cv2, duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "../lineart-layer-exclusion/tools/exclusion"))
import q13_panels as Q, q18_r2 as M  # noqa

DELIVERIES = [  # (対応表, 画のフォルダー)
    ("data/census/pc5_text_box_layers_20261207/pc_order5_text_box_layers_images_check_20261207.csv",
     "data/census/pc5_text_box_layers_20261207/pc_order5_text_box_layers_images_20261207"),
    ("data/census/pc4_frame_layers_20261206/pc_order4_frame_layers_images_check_20261206.csv",
     "data/census/pc4_frame_layers_20261206/pc_order4_frame_layers_images_20261206"),
]
OUT = os.path.join(ROOT, "data/pc15")
# 作者の確かめ(規則は動かさず、行も消さない。別の列で持つ)
AUTHOR = {("F:\\manuscripts\\2024b\\fitness\\kurip - nomerge\\page0040.clip", 34): ("panel_frame", "作者 2026-12-07「a」(コマの枠)")}
INSTRUMENT = "pc15_text_box_table v1 (q18_r2.regions on layer ink<128)"


def rule_layers():
    c = duckdb.connect(os.path.join(ROOT, "../census_db/manuscripts.duckdb"), read_only=True)
    return c.execute("""select l.page_path, l.layer_id, l.name, vk.v_layer_kind,
          regexp_extract(l.page_path, 'manuscripts\\\\([^\\\\]+)', 1) yr
        from layers l join layers pa on pa.page_path=l.page_path and pa.layer_id=l.parent_id
        join v_layer_kind vk on vk.page_path=l.page_path and vk.layer_id=l.layer_id
        where regexp_matches(l.name,'^コマ\\s*\\d+$') and pa.name='text' and vk.v_layer_kind not in ('folder','frame_folder')
        order by 1, 2""").fetchall()


def era_of(yr):
    return "2023b+" if yr >= "2023b" else "pre2023b"


def main(extra=()):
    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    have = {}
    for chk, d in list(DELIVERIES) + list(extra):
        for r in csv.DictReader(open(os.path.join(ROOT, chk), encoding="utf-8")):
            if r["kind"] != "layer" or r["status"] != "描いた": continue
            have.setdefault((r["page_path"], int(r["layer_id"])), (os.path.join(ROOT, d, r["file"]), float(r["scale"]), r["layer_shown_bit0"]))
    tally = collections.Counter(); rows = []
    for page, lid, name, kind, yr in rule_layers():
        era = era_of(yr)
        if era != "2023b+": tally["not used: pre2023b (作者が見ていない年代)"] += 1; continue
        if (page, lid) not in have: tally["not used: no_layer_image"] += 1; continue
        f, scale, shown = have[(page, lid)]
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        img = np.where(g < 128, 0, 255).astype(np.uint8)
        if not (img < 128).any(): tally["not used: layer_blank"] += 1; continue
        regs = M.regions(img < 128, Q.stroke_width(img))
        tally["used layers"] += 1
        if not regs: tally["layers with 0 boxes"] += 1
        md5 = hashlib.md5(g.tobytes()).hexdigest()
        key = hashlib.sha1(f"{page}|{lid}".encode()).hexdigest()[:12]
        for i, m in enumerate(sorted(regs, key=lambda m: (np.nonzero(m)[0].min(), np.nonzero(m)[1].min()))):
            ys, xs = np.nonzero(m)
            mf = os.path.join("data/pc15/masks", f"{key}_L{lid}_{i:02d}.png")
            cv2.imwrite(os.path.join(ROOT, mf), m.astype(np.uint8) * 255)
            rows.append({"page_path": page, "layer_id": lid, "box_idx": i, "how": "text_box_layer", "layer_name": name,
                         "v_layer_kind": kind, "era": era, "layer_shown": shown == "1",
                         "bbox": [int(xs.min() / scale), int(ys.min() / scale), int((xs.max() + 1) / scale), int((ys.max() + 1) / scale)],
                         "area": int(round(m.sum() / scale / scale)), "bbox_img": [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
                         "scale": scale, "layer_image_md5": md5, "mask_file": mf, "rule": "non-folder layer, name ^コマ\\s*\\d+$, parent folder name 'text'",
                         "evidence": "PC14 author 20/20 layers, boxes exact 19/20", "instrument": INSTRUMENT,
                         "author_check": AUTHOR.get((page, lid), (None, None))[0], "author_check_src": AUTHOR.get((page, lid), (None, None))[1]})
    grp = collections.defaultdict(set)
    for r in rows: grp[r["layer_image_md5"]].add((r["page_path"], r["layer_id"]))
    for r in rows:
        g_ = sorted(grp[r["layer_image_md5"]]); r["same_image_group_size"] = len(g_)
        r["same_image_first"] = g_[0] == (r["page_path"], r["layer_id"])
    out = os.path.join(OUT, "text_box_table_v1_20261207.jsonl")
    with open(out, "w") as fo:
        for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("モノローグの枠の表 v1")
    for k, v in sorted(tally.items()): print("   ", k, v)
    print("行(枠)", len(rows), "/ 層", len({(r['page_path'], r['layer_id']) for r in rows}), "/ 頁", len({r['page_path'] for r in rows}))
    u = [r for r in rows if r["same_image_first"]]
    print("同じ層の画の組を1つに数えた: 枠", len(u), "/ 層", len({(r['page_path'], r['layer_id']) for r in u}))
    print("作品ごとの枠:", collections.Counter(r["page_path"].split("\\")[3] for r in rows))
    print("→", out, hashlib.sha256(open(out, "rb").read()).hexdigest())


if __name__ == "__main__":
    ex = []
    for a in sys.argv[1:]:
        chk, d = a.split("::"); ex.append((chk, d))
    main(ex)
