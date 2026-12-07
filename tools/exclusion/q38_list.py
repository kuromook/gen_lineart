"""Q38(作者の裁定、計画 追補4): R2 1 × 名前の外 × 未問 の層を全部並べる。出力 data/q35/q38_ruling_list_20261208.csv"""
import csv, collections
exec(open("tools/exclusion/kk_explore_train.py").read().split("G = collections.defaultdict")[0].replace("print(", "(lambda *a, **k: None)("))
def R2(f): return f["pb"] >= .999 and f["rshare"] >= .8 and f["page_frac"] < .02 and f["w_med"] is not None and 30 <= f["w_med"] <= 160 and f["aspect"] >= 1.8
asked = set()
for fn in ["data/q35/q35_draw20_20261206.csv", "data/q35/q36_draw30_20261207.csv", "data/q35/q37_draw_x30_20261208.csv", "data/q35/q37_draw30_20261208.csv"]:
    asked |= {(r["page_path"], r["layer_id"]) for r in csv.DictReader(open(fn))}
out = []
for k in body:
    if not body[k]["nrect"] or names.get(k, "") in E or k in asked: continue
    f = feats(k)
    if R2(f): out.append([k[0], k[1], names.get(k, ""), year(k[0]), wd(k[0]), side(k[0]), f["pb"], round(f["page_frac"], 5), f["w_med"], round(f["aspect"], 2)])
with open("data/q35/q38_ruling_list_20261208.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["page_path", "layer_id", "layer_name", "year", "work", "side", "pure_black", "page_frac", "w_med", "aspect"]); w.writerows(out)
for o in out: print(o[2:])
