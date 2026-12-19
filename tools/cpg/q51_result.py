"""Q51 の答え → 札と主の値(登録 doc/q51_cpg_kk_rule3_extension_hearing_registration_20261219.md)。問いごとに最新の行。
使い方: q51_result.py 1 / 2 / all(all は2便を合わせて形ごとに読みを印字。形 A と B は足さない)。札 outbox/q51_s<N>_cpg_author_labels_20261219.csv"""
import json, csv, collections, hashlib, sys
LAB = {"picture": "絵", "kuro_keshi": "黒消し", "kakimoji_motion": "描き文字・動きの線", "effect": "効果線", "balloon": "フキダシ", "color_shade": "彩色・陰影", "other": "その他", "__none__": "どれでもない", "__unknown__": "分からない"}
def load(S):
    tag = f"s{S}"; H = f"data/frames/q51_{tag}/"; iid = f"q51_cpg_layer_kind_{tag}_20261219"
    arm = {r["id"]: r for r in json.load(open(H + "arm_log.json"))}; ans = {}; n = 0
    for l in open(H + iid + "_answers.jsonl"):
        a = json.loads(l)
        if a["interview_id"] == iid: ans[a["item_id"]] = a; n += 1
    assert set(ans) == set(arm), "答えの無い問いがある"
    print(f"便 {tag}: 答えの行 {n} / 問い {len(ans)}(選び直し {n - len(ans)}、最新を数える)/ 最後の答え {max(a.get('received_at','') for a in ans.values())}")
    fn = f"outbox/q51_{tag}_cpg_author_labels_20261219.csv"
    with open(fn, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["cpg_path", "index", "author_label", "author_value", "comment", "candidate", "interview_id", "item_id", "received_at"])
        for i in sorted(arm):
            a = ans[i]; w.writerow([arm[i]["cpg_path"], arm[i]["index"], LAB.get(a["value"], a["value"]), a["value"], a.get("comment") or "", arm[i]["candidate"], iid, i, a.get("received_at", "")])
    print("札", fn, "行", len(arm), hashlib.sha256(open(fn, "rb").read()).hexdigest())
    return [(arm[i], LAB.get(ans[i]["value"], ans[i]["value"]), ans[i].get("comment") or "") for i in sorted(arm)]
R = []
for S in ([1, 2] if sys.argv[1] == "all" else [int(sys.argv[1])]): R += load(S)
print("\n## 全行(形・年・親・作者 / 一言)")
for a, lab, c in R: print(f"  {a['id']} {a['candidate'][:1]} {a['year_label']} {a['parent_name']} → {lab} / {c}")
print("\nNC1 一言に「頁に無い」「合ってない」:", sum(("頁に無い" in c or "合ってない" in c) for _, _, c in R), "(予想 ≤ 1)")
print("\n## 主の値(形ごと。足さない)")
for k, need, allow in (("A", 4, 0), ("B", 20, 1)):
    G = [(lab, c) for a, lab, c in R if a["candidate"].startswith(k)]
    den = [x for x in G if x[0] != "分からない"]; kk = sum(x[0] == "黒消し" for x in den); non = len(den) - kk
    print(f"  {k}: 層 {len(G)} / 分母(分からない を除く){len(den)} / 黒消し {kk} / 黒消し以外 {non} 内訳 {dict(collections.Counter(x for x, _ in den if x != '黒消し'))}")
    if sys.argv[1] != "all": continue
    if len(den) < need: print(f"     読み: 分母 < {need} → 判定保留")
    elif non <= allow: print(f"     読み: 黒消し以外 ≤ {allow} → 規則3 を広げる候補としてユーザーに上げる")
    elif k == "B" and kk * 2 <= len(den): print("     読み: 黒消しが半分以下 → 頁の根の直下は黒消しの置き場ではない")
    else: print("     読み: 名前と場所だけでは決まらない、規則にしない")
