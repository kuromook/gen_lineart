#!/usr/bin/env python
"""**コマの中の面 20 の作者の答えを census の表にする**(Track PC の受け渡し
`note_pc_r_census_faces_v1_and_shade_answers_20261210.md`。面の表 v1 は census に置くだけで、統合は別に決める)。

- 入力(PC から写し、`data/census_full/panel_cut/pc16_faces/`): 面の表 v1(`SHA256SUMS` で照合)・答え `pc16_answers.jsonl`
  (item_id ごとに最後の行)・面の一覧 `pc16_check_list.csv`
- 点検: 答えの item = 面の表の `author_check_id` の item(過不足なし)/ 答えの値 = 面の表の `author_check` /
  一覧の (層, 面積) = 面の表の (layer_id, area)
- 層の役は census の `panel_cut_layers_20261203.csv`(1層1役)から写す。**名前の推しの列(`ink_fill_name_guess` ほか)に
  作者の答えを並べ、聞いた面の数と答えを役ごとに印字する**(規律13: 的中率は聞いた層だけの数。割合として引用しない)
- **問いは「面を過不足なく切ったか」**で、陰影か面かは聞いていない(「陰影」は「その他」の一言で出た)。○ は「陰影でない」ではない

出力(非公開): `data/census_full/panel_cut/pc16_faces/pc16_author_answers_20261210.csv`(20行、1行1面)

    ./venv/bin/python tools/census/pc16_author_answers_20261210.py
"""
import collections
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full", "panel_cut")
F = os.path.join(D, "pc16_faces")
FACES = os.path.join(F, "face_table_v1_20261210.jsonl")
FACES_SHA = "4d4dbf693368ba04031a00e9df55d66db06e94c182a467bf3816148e5940d2b1"
ANS = os.path.join(F, "pc16_answers.jsonl")
CHECK = os.path.join(F, "pc16_check_list.csv")
LAYERS = os.path.join(D, "panel_cut_layers_20261203.csv")
OUT = os.path.join(F, "pc16_author_answers_20261210.csv")
QUESTION = "青で囲った所は、このコマの中の塗りの面を1つ、過不足なく切っていますか?"


def main() -> int:
    print("[コマの中の面 20 の作者の答え(PC の受け渡し 12-10)]")
    h = hashlib.sha256()
    with open(FACES, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    print(f"    面の表 v1 sha256 一致: {h.hexdigest() == FACES_SHA}")
    if h.hexdigest() != FACES_SHA:
        return 1
    faces, n = {}, 0
    for line in open(FACES, encoding="utf-8"):
        n += 1
        r = json.loads(line)
        if r["author_check_id"]:
            faces[r["author_check_id"]] = r
    ans, nl = {}, 0
    for line in open(ANS, encoding="utf-8"):
        nl += 1
        r = json.loads(line)
        ans[r["item_id"]] = r
    chk = {r["id"]: r for r in csv.DictReader(open(CHECK, encoding="utf-8"))}
    print(f"    面 {n:,} / 作者に見せた面 {len(faces)} / 答えの行 {nl}(item {len(ans)}、同じ item の先の行 {nl - len(ans)} は後の行で置いた)/ 一覧 {len(chk)}")
    bad = collections.Counter()
    if set(faces) != set(ans) or set(faces) != set(chk):
        bad["item の集合が食い違う"] += 1
    bad["答えの値が面の表と違う"] += sum(ans[i]["value"] != faces[i]["author_check"] for i in faces if i in ans)
    bad["一覧の層・面積が面の表と違う"] += sum((int(chk[i]["layer"]), int(chk[i]["area"])) != (faces[i]["layer_id"], faces[i]["area"])
                                     for i in faces if i in chk)
    role = {(r["page_path"], int(r["layer_id"])): r["role"] for r in csv.DictReader(open(LAYERS, encoding="utf-8"))}
    bad["census の層の表に無い"] += sum((faces[i]["page_path"], faces[i]["layer_id"]) not in role for i in faces)
    bad = +bad
    if bad:
        for k, v in bad.items():
            print(f"    **食い違い** {k} {v}")
        return 1
    out = []
    for i in sorted(faces):
        f, a = faces[i], ans[i]
        out.append(dict(item_id=i, page_path=f["page_path"], layer_id=f["layer_id"], panel_layer_id=f["panel_layer_id"],
                        panel_comp_idx=f["panel_comp_idx"], comp_idx=f["comp_idx"], era=f["era"], fill_kind=f["fill_kind"],
                        area=f["area"], role_census=role[(f["page_path"], f["layer_id"])],
                        author_value=a["value"], author_label=a["label"], author_comment=a["comment"],
                        question=QUESTION, label_source="作者", answered_at=a["received_at"]))
    for rl in sorted({r["role_census"] for r in out}):
        s = [r for r in out if r["role_census"] == rl]
        print(f"    役 {rl}: 聞いた面 {len(s)}。答え: " + " / ".join(
            f"{a}{'「' + c + '」' if c else ''} {b}" for (a, c), b in collections.Counter((r["author_label"], r["author_comment"]) for r in s).most_common()))
    print("    但し書き: 聞いた面は面積 ≥ 6,000 から年代で寄せて引いた 20(PC の抽選)。役ごとの数は割合として引用しない")
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"    → {OUT}({len(out)} 行、非公開)。0 違い")
    return 0


if __name__ == "__main__":
    sys.exit(main())
