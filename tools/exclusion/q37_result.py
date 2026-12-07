"""Q37 結果(X 19行): 行ごとに作者の答え(最新の行)と、計画の仮の規則 R の値を印字。"""
import json, collections, csv
exec(open("tools/exclusion/kk_explore_train.py").read().split("G = collections.defaultdict")[0].replace("print(", "(lambda *a, **k: None)("))
def R(f): return f["pb"] >= .999 and f["rshare"] >= .8 and f["page_frac"] < .005 and f["w_med"] is not None and 30 <= f["w_med"] <= 130 and f["aspect"] >= 1.8
D = "data/frames/q37_hearing/"
ans = {}
for l in open(D + "q37_kuro_keshi_outside_7names_20261209_answers.jsonl"): a = json.loads(l); ans[a["item_id"]] = a
arm = json.load(open(D + "arm_log.json"))
print("X 19行:", dict(collections.Counter(ans[r["id"]]["label"] for r in arm)))
tab = collections.Counter()
for r in sorted(arm, key=lambda r: (r["year"], r["layer_name"])):
    k = (r["page_path"], str(r["layer_id"])); f = feats(k); a = ans[r["id"]]
    tab[(int(R(f)), a["label"])] += 1
    print(f"  {r['id']} {r['src']:8} {r['year']:6} {wd(k[0]):14} 名前 {r['layer_name'][:10]:10} 側 {side(k[0])} R {int(R(f))} 純黒 {f['pb']} 幅 {f['w_med']} 縦横 {round(f['aspect'] or 0, 2)} 頁 {f['page_frac']:.4f} → {a['label']}" + (f"「{a['comment']}」" if a.get("comment") else ""))
print("R × 答え", dict(tab))
