""".cpg に名前の裁定を当てたときの当たりを数える(曝露。的中ではない)。印字 data/cpg/cpg_name_rule_counts_20261212.txt
テキストの層の名前(台詞)は印字しない。"""
import csv, collections, re, os
os.makedirs("data/cpg", exist_ok=True)
R = list(csv.DictReader(open("../lineart-census/data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv")))
print(len(R), "層 /", len({r["cpg_path"] for r in R}), "頁")
KK = {"縦", "横", "横短", "縦短", "二本消し", "三本消し", "keshi"}
BT = {"おどろ1114", "おどろ1136", "おどろ1135", "おどろ515", "おどろ513", "マーブル DE361", "トローン1024"}
KM = re.compile("描き文字|書き文字|かき文字")
def show(tag, rows):
    print(f"\n## {tag}: {len(rows)} 層 / {len({r['cpg_path'] for r in rows})} 頁 / {len({r['cpg_path'].split(chr(92))[3] for r in rows})} 作品")
    print("  名前", collections.Counter(r["name"] for r in rows if r["ext"] != ".ctx").most_common(12), "(テキスト", sum(r["ext"] == ".ctx" for r in rows), ")")
    print("  ext", collections.Counter(r["ext"] for r in rows).most_common(), " cra", collections.Counter(r["cra_status"] for r in rows if r["ext"] == ".cra").most_common())
    print("  年", sorted(collections.Counter(r["cpg_path"].split("\\")[2] for r in rows).items()))
show("黒消し 完全一致", [r for r in R if r["name"] in KK])
show("黒消し 近い名前(大小・空白・含む)", [r for r in R if r["name"] not in KK and (r["name"].strip().lower() in {k.lower() for k in KK} or "消し" in r["name"] or "keshi" in r["name"].lower())])
show("背面処理 品番 完全一致", [r for r in R if r["name"] in BT])
show("背面処理 品番を含む・完全一致でない", [r for r in R if r["name"] not in BT and any(b in r["name"] for b in BT)])
show("描き文字 N", [r for r in R if KM.search(r["name"]) and not r["name"].startswith("下絵")])
for fname in ("背面処理", "描き文字"):
    fold = {(r["cpg_path"], r["index"]) for r in R if r["name"] == fname and r["ext"] == ".clf"}
    ch = [r for r in R if (r["cpg_path"], r["parent_index"]) in fold]
    show(f"フォルダー {fname}({len(fold)})の直下", ch)
