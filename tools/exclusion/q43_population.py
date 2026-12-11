"""Q43 の発注の一覧(統計量): 名前 effect の層(Q31 の一覧 2,294)のうち、作者の札が無く、Q42 の評価に出た作品の外の層 × その頁の panels_v2 のコマ。
落とした数は理由別に印字(規律9)。出力 outbox/q43_panel_stats_order_20261211.csv"""
import csv, collections, hashlib, duckdb, json
K = lambda r: (r["page_path"], r["layer_id"])
order = list(csv.DictReader(open("outbox/q31_effect_layers_a3r_order_20261125.csv")))
lab = {K(r) for r in csv.DictReader(open("data/census/q40_labels_20261210/q_effect_author_labels_v3_20261210.csv"))}
used_works = {l.split()[3] for l in open("data/q42/q42_result_print_20261211.txt") if l.startswith("  T1 ") or l.startswith("  T2 ")}
excl = {r["page_path"] for r in csv.DictReader(open("../lineart-census/data/census_full/author_exclusions.csv"))}
cs = {r["page_path"]: r for r in csv.DictReader(open("../lineart-census/data/census_full/content_same_pages_v1_20261210.csv"))}
grp = collections.defaultdict(list)
for p, r in cs.items():
    if r["content_group"]: grp[r["content_group"]].append(r)
def keep(p):  # バイト同一は古い方、バイト違い・中身同じは新しい方(同点は外さず印)
    r = cs.get(p)
    if not r or not r["content_group"]: return "ok"
    g = grp[r["content_group"]]
    same = [x for x in g if x["f_sha256"] == r["f_sha256"]]
    if min(same, key=lambda x: (x["year_label"], x["page_path"]))["page_path"] != p: return "バイト同一の遅い方"
    if r["bytes_differ"] == "1" and r["newest_in_group"] != "1" and r["newest_tie"] != "1": return "中身が同じ頁の古い方"
    return "ok"
work = lambda p: p.split("\\")[3]
drop = collections.Counter(); L = []
for r in order:
    k = K(r); p = r["page_path"]
    if k in lab: drop["作者の札がある"] += 1; continue
    if p in excl: drop["恒久除外"] += 1; continue
    if work(p) in used_works: drop["Q42 の評価に出た作品"] += 1; continue
    s = keep(p)
    if s != "ok": drop[s] += 1; continue
    L.append(k)
c = duckdb.connect("../census_db/census_panels.duckdb", read_only=True)
out = []; nopanel = 0
for p, lid in L:
    P = c.execute("select layer_id, comp_idx, bbox, mask_file, excluded, full_canvas from panels_v2 where page_path=?", [p]).fetchall()
    P = [x for x in P if not x[4] and not x[5]]
    if not P: nopanel += 1; continue
    for pl, comp, bb, mf, _, _ in P:
        out.append(dict(page_path=p, layer_id=lid, panel_layer_id=pl, comp_idx=comp, panel_bbox=json.dumps(bb), panel_mask_file=mf, layer_author_label=""))
drop["層: 頁に使えるコマが無い"] = nopanel
print("名前 effect の層", len(order), "落とした:", dict(drop))
print("層", len({(o['page_path'], o['layer_id']) for o in out}), "頁", len({o['page_path'] for o in out}), "作品", len({work(o['page_path']) for o in out}), "層×コマ", len(out), "マスク", len({o['panel_mask_file'] for o in out}))
print("時期 2020〜 の層", len({(o['page_path'], o['layer_id']) for o in out if o['page_path'].split(chr(92))[2] >= '2020'}))
fn = "outbox/q43_panel_stats_order_20261211.csv"
with open(fn, "w", newline="") as f: w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(fn, hashlib.sha256(open(fn, "rb").read()).hexdigest()[:16])
