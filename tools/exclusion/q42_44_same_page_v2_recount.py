"""census の中身が同じ頁 v2(keep・kept_by)で Q42〜Q44 の行を引き直したときの前後(基盤 12-10 の約束、規律10)。
保留 = keep が空 かつ バイトの違う組。keep が空でも 組が1頁 か バイト同一の組 は v2 の対象外(写しの組の規則のまま)。
印字 data/q44/q42_44_same_page_v2_recount_20261212.txt"""
import csv, collections, json
V = {r["page_path"]: r for r in csv.DictReader(open("../lineart-census/data/census_full/content_same_pages_v2_20261212.csv"))}
def cls(p):
    r = V.get(p)
    if r is None: return "表に無い"
    if r["keep"] == "1": return "keep=1"
    if r["keep"] == "0": return "keep=0(落とす)"
    return "保留" if r["bytes_differ"] == "1" else "v2 の対象外(組1頁・バイト同一)"
def chk(tag, rows):
    c = collections.Counter(cls(r["page_path"]) for r in rows); print(f"{tag}: {len(rows)} {dict(c)}")
    for r in rows:
        if cls(r["page_path"]) in ("keep=0(落とす)", "保留"): print("   ", r.get("q") or r.get("id") or "", r.get("group", ""), cls(r["page_path"]), V[r["page_path"]]["kept_by"])
chk("Q41/Q42 T1 の30行", json.load(open("data/frames/q41_hearing/arm_log.json")))
chk("Q43 の30行", list(csv.DictReader(open("data/q43/q43_draw30_20261211.csv"))))
chk("Q44 の30行", list(csv.DictReader(open("data/q44/q44_draw30_20261212.csv"))))
S42 = [r for r in csv.DictReader(open("data/census/q42_panel_stats_20261211/q42_panel_stats_v1_20261211.csv")) if r["status"] == "計れた"]
print("Q42 統計量 計れた", len(S42), dict(collections.Counter(cls(r["page_path"]) for r in S42)))
S43 = [r for r in csv.DictReader(open("data/census/q43_panel_stats_20261211/q43_panel_stats_v1_20261211.csv")) if r["status"] == "計れた"]
print("Q43 統計量 計れた", len(S43), dict(collections.Counter(cls(r["page_path"]) for r in S43)))
