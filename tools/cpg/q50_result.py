"""Q50 便の答え → 札と外れの印字(計画 doc/q50_cpg_page_ruling_ui_plan_20261218.md)。問いごとに最新の行。
初期値を残した・変えた数は印字だけ(的中率にしない)。外れ = 機械の札と作者の札が違う層を 出所 × 機械 × 作者 で数える。裁定の札が変えられたら例外として印字。
使い方: q50_result.py <便>。印字 data/cpg/q50_b<NN>_result_print_20261218.txt / 札 outbox/q50_b<NN>_cpg_author_labels_20261218.csv"""
import json, csv, collections, hashlib, sys
B = int(sys.argv[1]); tag = f"b{B:02d}"; H = f"data/frames/q50_{tag}/"; iid = f"q50_cpg_page_ruling_{tag}_20261218"
arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}
ans = {}; n = 0
for l in open(H + iid + "_answers.jsonl"):
    a = json.loads(l)
    if a["interview_id"] == iid: ans[a["item_id"]] = a; n += 1
assert set(ans) == set(arm)
LAB = {"picture": "絵", "kuro_keshi": "黒消し", "kakimoji_motion": "描き文字・動きの線", "effect": "効果線", "back_tone": "背面処理トーン", "balloon": "フキダシ", "color_shade": "彩色・陰影", "other": "その他", "__none__": "どれでもない", "__unknown__": "分からない"}
print(f"答えの行 {n} / 問い {len(ans)}(選び直し {n - len(ans)}、最新を数える)")
au = lambda i: LAB.get(ans[i]["value"], ans[i]["value"])
kept = sum(au(i) == arm[i]["machine_label"] for i in arm)
print(f"初期値のまま {kept} / 変えた {len(arm) - kept}(印字だけ。的中率にしない)")
print("作者の札:", dict(collections.Counter(au(i) for i in arm)))
print("\n## 全行(頁・層の名・非表示・出所・機械 → 作者 / 一言)")
for i in sorted(arm):
    r = arm[i]; mark = "" if au(i) == r["machine_label"] else "  ← 変えた"
    print(f"  {i} 頁{r['page_no']:>2} {r['year']} {r['name'][:10]!r} 非表示{r['hidden_self_or_ancestor']} {r['machine_source']}: {r['machine_label']} → {au(i)} / {ans[i].get('comment') or ''}{mark}")
print("\n## 外れ(出所 × 機械 × 作者)")
for k, v in sorted(collections.Counter((arm[i]["machine_source"], arm[i]["machine_label"], au(i)) for i in arm if au(i) != arm[i]["machine_label"]).items()): print(" ", k, v)
ex = [i for i in arm if arm[i]["machine_source"] == "ruling" and au(i) != arm[i]["machine_label"] and au(i) != "分からない"]
print(f"\n## 裁定の札の例外: {len(ex)}", [(i, arm[i]["name"], arm[i]["machine_label"], au(i), ans[i].get("comment")) for i in ex])
fn = f"outbox/q50_{tag}_cpg_author_labels_20261218.csv"
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["cpg_path", "index", "author_label", "author_value", "comment", "machine_label", "machine_source", "prefill_kept", "interview_id", "item_id", "received_at"])
    for i in sorted(arm):
        a = ans[i]; w.writerow([arm[i]["cpg_path"], arm[i]["index"], au(i), a["value"], a.get("comment") or "", arm[i]["machine_label"], arm[i]["machine_source"], int(au(i) == arm[i]["machine_label"]), iid, i, a.get("received_at", "")])
print("\n札", fn, "行", len(arm), hashlib.sha256(open(fn, "rb").read()).hexdigest())
