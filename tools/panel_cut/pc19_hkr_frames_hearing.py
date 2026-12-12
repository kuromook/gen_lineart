"""PC19: HKR(.cpg)の 20頁で、コマ枠の在りかと分けるときに扱いが要る形を作者に聞く問いを作る(登録 doc/pc19_register_cpg_hkr_frames_20261212.md)。
出力 data/pc19/check/(questions.json・pc19_check_list.csv・img/)。絵は census の納品をそのまま写す(縮小しない)。
"""
import os, json, csv, random, shutil, collections
import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data/census/cpg_hkr_pixels_20261212")
IMG = os.path.join(SRC, "cpg_hkr_pixels_20261212")
LAY = os.path.join(ROOT, "../lineart-layer-sort/data/comicstudio/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")
OUT = os.path.join(ROOT, "data/pc19/check")
SEED, N_MULTI, N_SINGLE, MAX_LAYERS = 20261212, 14, 6, 4


def main():
    os.makedirs(os.path.join(OUT, "img"), exist_ok=True)
    T = f"read_csv_auto('{os.path.join(SRC, 'cpg_hkr_pixels_table_20261212.csv')}', all_varchar=true)"
    L = f"read_csv_auto('{LAY}', all_varchar=true)"
    rows = duckdb.sql(f"""select t.cpg_path, t.kind, t."index", t.ext, t.file, cast(t.n_px_alpha_gt0 as bigint) npx, l.name
                         from {T} t left join {L} l on l.cpg_path=t.cpg_path and l."index"=t."index" """).fetchall()
    pages = collections.defaultdict(lambda: {"page": None, "cra": []})
    for cp, kind, idx, ext, f, npx, name in rows:
        if kind == "page": pages[cp]["page"] = f
        elif ext == ".cra" and f: pages[cp]["cra"].append((name or "", int(idx), f, npx or 0))
    n0 = sorted(p for p, v in pages.items() if not v["cra"])
    multi = sorted(p for p, v in pages.items() if len(v["cra"]) >= 2)
    single = sorted(p for p, v in pages.items() if len(v["cra"]) == 1)
    print(f"頁 {len(pages)} / 画のある .cra 0 の頁(外す) {len(n0)} / 2層以上 {len(multi)} / 1層 {len(single)}")
    rnd = random.Random(SEED); rnd.shuffle(multi); rnd.shuffle(single)
    pick = [(p, "multi") for p in multi[:N_MULTI]] + [(p, "single") for p in single[:N_SINGLE]]
    rnd.shuffle(pick)
    items, lst = [], []
    for i, (p, st) in enumerate(pick, 1):
        qid = f"h{i:02d}"; v = pages[p]
        def key(c):
            nm = c[0]; return (0 if ("線画" in nm or "背景" in nm) else 1, -c[3])
        show = sorted(v["cra"], key=key)[:MAX_LAYERS]
        imgs = []
        shutil.copy(os.path.join(IMG, v["page"]), os.path.join(OUT, "img", f"{qid}_page.png"))
        imgs.append({"src": f"img/{qid}_page.png", "caption": "頁(合成)"})
        for nm, idx, f, npx in show:
            shutil.copy(os.path.join(IMG, f), os.path.join(OUT, "img", f"{qid}_L{idx}.png"))
            imgs.append({"src": f"img/{qid}_L{idx}.png", "caption": f"層「{nm}」だけ", **({"target": True} if "線画" in nm else {})})
        it = {"id": qid, "version": "pc19_v1", "images": imgs}
        if len(v["cra"]) == 1: it["prefill"] = "in_line"
        items.append(it)
        lst.append(dict(id=qid, stratum=st, cpg_path=p, n_cra_drawn=len(v["cra"]), shown=";".join(f"{c[1]}:{c[0]}" for c in show),
                        not_shown=len(v["cra"]) - len(show), prefill=it.get("prefill", "")))
    q = {"interview_id": "pc19_hkr_frames_20261212", "page_title": "線画に描かれたコマ枠 20頁(HKR)",
         "question": "この頁のコマ枠は、どこに描かれていますか?",
         "unit": "頁(合成の絵と、絵のある層を並べた)",
         "decides": "線画からコマ枠を分けるやり方が決まる。分けるとき、コマ枠に入れる・入れないものがあれば一言に書いてください(例: フキダシの線、断ち切り)",
         "choices": [{"value": "in_line", "label": "線画の層の中", "help": "線画と同じ層に描いてある"},
                     {"value": "other_layer", "label": "別の層", "help": "一言に層の名を"},
                     {"value": "no_frame", "label": "コマ枠が無い頁", "help": ""},
                     {"value": "other", "label": "その他", "help": "一言に書いてください"}],
         "toggles": [{"value": "tachikiri", "label": "断ち切り", "help": "枠の無い辺がある", "key": "z"},
                     {"value": "butinuki", "label": "ぶち抜き", "help": "絵が枠を越える", "key": "x"},
                     {"value": "balloon_on_frame", "label": "フキダシが枠にかかる", "help": "", "key": "c"},
                     {"value": "frameless_panel", "label": "枠の無いコマ", "help": "", "key": "v"},
                     {"value": "text_outside", "label": "枠の外に描き文字・字", "help": "", "key": "b"},
                     {"value": "nombre_dust", "label": "線画の層に頁番号・紙のごみ", "help": "", "key": "n"}],
         "items": items}
    json.dump(q, open(os.path.join(OUT, "questions.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "pc19_check_list.csv"), "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(lst[0])); wr.writeheader(); [wr.writerow(r) for r in lst]
    print("引いた", len(lst), dict(collections.Counter(r["stratum"] for r in lst)), "/ 初期値", sum(1 for r in lst if r["prefill"]),
          "/ 層を見せきれない頁", [(r["id"], r["not_shown"]) for r in lst if r["not_shown"]])


if __name__ == "__main__":
    main()
