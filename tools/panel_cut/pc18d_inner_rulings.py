"""PC18 追補4: 外側 20 の内側 61 を1つずつ作者が裁定する問いを 3 便に(data/pc18/check4/b1..b3)。
初期値: 作者の外側の答え —— 青がコマではない → not_panel / それ以外 → panel。
"""
import os, json, csv, collections
import numpy as np, cv2, duckdb
import pc18_nested_panels as N

OUT = os.path.join(N.ROOT, "data/pc18/check4")
LISTS = ["check/pc18_check_list.csv", "check2/pc18b_check_list.csv", "check3/b1/list.csv", "check3/b2/list.csv", "check3/b3/list.csv"]
ANS = ["pc18_answers", "pc18b_answers", "pc18c_b1_answers", "pc18c_b2_answers", "pc18c_b3_answers"]
MIXED = {"o112", "o115", "o126", "o221", "o225"}
EXPECT_OUTERS, EXPECT_INNERS = 20, 61
COPY_NEWER = {"o109", "n14", "o305"}  # 追補4b: 写しの古くない方(census page_file_copies の earliest_in_group=0)。古い方は m14・o309・o224


def main():
    A, L = {}, {}
    for f in ANS:
        for l in open(os.path.join(N.ROOT, "data/pc18", f + ".jsonl")): r = json.loads(l); A[r["item_id"]] = r
    for f in LISTS:
        for r in csv.DictReader(open(os.path.join(N.ROOT, "data/pc18", f))): L[r["id"]] = r
    sel = sorted(k for k, a in A.items() if k in MIXED or (a["value"] in ("inner_not_panel", "behind") and int(L[k]["n_inner"]) >= 2))
    n_in = sum(int(L[k]["n_inner"]) for k in sel)
    print("外側", len(sel), "内側", n_in, sel); assert (len(sel), n_in) == (EXPECT_OUTERS, EXPECT_INNERS)
    pf = {r["page_path"]: r for r in csv.DictReader(open(os.path.join(N.ROOT, "../lineart-census/data/census_full/page_file_copies_20261123.csv"), encoding="utf-8-sig"))}
    newer = {k for k in sel if pf[L[k]["page_path"]]["copy_group"] and pf[L[k]["page_path"]]["earliest_in_group"] == "0"}
    assert newer == COPY_NEWER, newer
    sel = [k for k in sel if k not in newer]
    print("写しの古くない方を外した: 外側", len(newer), "内側", sum(int(L[k]["n_inner"]) for k in newer), "→ 外側", len(sel), "内側", sum(int(L[k]["n_inner"]) for k in sel))
    c = duckdb.connect(); c.execute("attach '%s' as cp (read_only)" % os.path.join(N.ROOT, "../census_db/census_panels.duckdb"))
    _np, _nb, out = N.nests(c)
    outer = collections.defaultdict(list)
    for a, b, ov in out: outer[(a["page_path"], a["layer_id"], a["comp_idx"])].append((a, b))
    prev = {}
    for p in N.PREV:
        for l in open(p):
            r = json.loads(l)
            if r.get("preview") and r["page_path"] not in prev: prev[r["page_path"]] = os.path.join(N.ROOT, "..", r["preview"])
    # 外側をまたがずに 3 便
    batches, cur = [], []
    target = [21, 20, 20]
    for k in sel:
        n = int(L[k]["n_inner"])
        if cur and len(batches) < 2 and sum(int(L[x]["n_inner"]) for x in cur) + n > target[len(batches)] + 3:
            batches.append(cur); cur = []
        cur.append(k)
    batches.append(cur)
    base = json.load(open(os.path.join(N.ROOT, "data/pc18/check2/questions.json")))
    for bi, ks in enumerate(batches, 1):
        d = os.path.join(OUT, f"b{bi}"); os.makedirs(os.path.join(d, "crops"), exist_ok=True)
        items, lst = [], []
        for k in ks:
            r = L[k]; key = (r["page_path"], int(r["outer_layer_id"]), int(r["outer_comp_idx"]))
            ab = outer[key]; cache = {}
            want = r["inner"].split(";")
            have = [f"{b['layer_id']}:{b['comp_idx']}" for _a, b in ab]
            assert sorted(want) == sorted(have), (k, want, have)
            img = cv2.imread(prev[key[0]]); h, w = img.shape[:2]
            def edge(M):
                Ms = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                return cv2.findContours(Ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            A0 = N.comp_of(ab[0][0], cache)
            pre = "not_panel" if A[k]["value"] == "inner_not_panel" else "panel"
            for j, (_a, b) in enumerate(sorted(ab, key=lambda t: (t[1]["layer_id"], t[1]["comp_idx"])), 1):
                qid = f"{k}_i{j}"
                im = img.copy()
                cv2.drawContours(im, edge(A0), -1, (40, 40, 220), 3)
                for _a2, b2 in ab:
                    if b2 is not b: cv2.drawContours(im, edge(N.comp_of(b2, cache)), -1, (150, 150, 150), 3)
                cv2.drawContours(im, edge(N.comp_of(b, cache)), -1, (230, 80, 0), 7)
                cv2.imwrite(os.path.join(d, "crops", f"{qid}_marked.png"), im)
                cv2.imwrite(os.path.join(d, "crops", f"{qid}_page.png"), img)
                items.append({"id": qid, "version": "pc18d_v2", "prefill": pre,
                              "images": [{"src": f"crops/{qid}_marked.png", "caption": "青(太い)= 問うもの、赤 = 外側のコマ、灰 = 同じ外側の中の他のもの", "target": True},
                                         {"src": f"crops/{qid}_page.png", "caption": "頁(印なし)"}]})
                lst.append(dict(id=qid, outer_id=k, outer_answer=A[k]["value"], prefill=pre, page_path=key[0],
                                outer_layer_id=key[1], outer_comp_idx=key[2], inner_layer_id=b["layer_id"], inner_comp_idx=b["comp_idx"],
                                work=r["work"], mixed_comment=k in MIXED))
        q = dict(base, interview_id=f"pc18d_inner_rulings_b{bi}_v2_20261213", page_title=f"大きいコマの中のもの 1つずつ({bi}/{len(batches)})",
                 question="青(太い線)で囲ったものはコマですか?", unit="青で囲ったもの1つ(同じ赤の中の他のものは灰)",
                 decides="コマの表 v3 で、この青をコマとして残すか外すかを決める(答えがそのまま表になる)。初期値は前に答えてもらった赤の答えから。違えば押し直してください",
                 choices=[{"value": "panel", "label": "コマ", "help": ""},
                          {"value": "not_panel", "label": "コマではない", "help": "モノローグ・フキダシ・メッセージなど"},
                          {"value": "other", "label": "その他", "help": "一言に書いてください"}],
                 items=items)
        json.dump(q, open(os.path.join(d, "questions.json"), "w"), ensure_ascii=False, indent=1)
        with open(os.path.join(d, "list.csv"), "w", newline="") as fo:
            wr = csv.DictWriter(fo, fieldnames=list(lst[0])); wr.writeheader(); [wr.writerow(x) for x in lst]
        print(f"便 {bi}: 外側 {len(ks)} 内側 {len(lst)} / 初期値", dict(collections.Counter(x["prefill"] for x in lst)), ks, flush=True)


if __name__ == "__main__":
    main()
