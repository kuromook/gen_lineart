"""PC16 便3 の頁を引く(登録 doc/pc16_register_faces_in_panels_order3_20261208.md)。
より前 20頁(作品ごとに1頁、乱数で 20作品)・2023b 以降 10頁(残る作品全部、各1頁)。seed 20261208。
落とした頁を理由別に印字する。出力: data/pc16/pc_order3_pages_20261208.csv と層の一覧。
"""
import os, csv, json, random, hashlib, collections
import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAYERS = os.path.join(ROOT, "data/census/panel_cut_layers_20261203/panel_cut_layers_20261203.csv")
EXCL = os.path.join(ROOT, "../lineart-census/data/census_full/author_exclusions.csv")
L20 = os.path.join(ROOT, "../lineart-fill-region/data/census/l_enclosed_fill_20_20261203/l_enclosed_fill_20_check_20261203.csv")
PREV = [os.path.join(ROOT, "data/pc4/pc4_text_only_preview_20261204.jsonl"), os.path.join(ROOT, "data/pc8/pc8_previews_order2_20261205.jsonl")]
OUT = os.path.join(ROOT, "data/pc16")
SEED = 20261208
FILL_ROLES = ("fill_layer", "tone_layer", "ink_fill_name_guess")
ORDER_ROLES = FILL_ROLES + ("line_name_guess", "line_and_fill_name_guess")


def preview_sha():
    sha, seen = {}, {}
    for p in PREV:
        for l in open(p):
            r = json.loads(l)
            if r["page_path"] in sha or not r.get("preview"): continue
            f = os.path.join(ROOT, "..", r["preview"])
            if f not in seen: seen[f] = hashlib.sha256(open(f, "rb").read()).hexdigest()
            sha[r["page_path"]] = seen[f]
    return sha


def main():
    os.makedirs(OUT, exist_ok=True)
    c = duckdb.connect()
    c.execute("attach '%s' as cp (read_only)" % os.path.join(ROOT, "../census_db/census_panels.duckdb"))
    c.execute(f"create view L as select * from read_csv_auto('{LAYERS}', all_varchar=true)")
    pages = c.execute(f"""with P as (select page_path, any_value(era) era, any_value("work") wk from cp.panels_v2
              where excluded is null or excluded='' group by 1),
         F as (select page_path, sum((role in {FILL_ROLES})::int) nf, sum((role='line_name_guess')::int) nl from L group by 1)
         select P.page_path, era, wk from P join F using(page_path) where nf>0 and nl>0 order by 1""").fetchall()
    excl = {r["page_path"] for r in csv.DictReader(open(EXCL, encoding="utf-8"))}
    l20 = {r["page_path"] for r in csv.DictReader(open(L20, encoding="utf-8")) if r["kind"] == "page"}
    sha = preview_sha(); cnt = collections.Counter(sha.values())
    drop = collections.Counter(); keep = collections.defaultdict(list)
    for p, era, wk in pages:
        if p in excl: drop["author_exclusion"] += 1; continue
        if wk in ("ako6", "ako7"): drop["L_main_works_ako6_ako7"] += 1; continue
        if p in l20: drop["L_20_pages"] += 1; continue
        if wk == "mayer" and "\\2024c\\" not in p: drop["mayer_not_2024c (author)"] += 1; continue
        if p not in sha: drop["no_preview_sha"] += 1; continue
        if cnt[sha[p]] > 1: drop["preview_sha_shared"] += 1; continue
        keep[(era, wk)].append(p)
    print("母集団", len(pages), "/ 落とした:", dict(drop))
    rnd = random.Random(SEED); pick = []
    for era, n in (("pre2023b", 20), ("2023b+", 10)):
        works = sorted(w for (e, w) in keep if e == era)
        print(era, "残る作品", len(works), "頁", sum(len(keep[(era, w)]) for w in works))
        chosen = works if len(works) <= n else sorted(rnd.sample(works, n))
        for w in chosen: pick.append((era, w, rnd.choice(sorted(keep[(era, w)]))))
    with open(os.path.join(OUT, "pc_order3_pages_20261208.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["page_id", "page_path", "era", "work"])
        for i, (era, w, p) in enumerate(pick, 1): wr.writerow([f"pc3f_{i:02d}", p, era, w]); print(f"pc3f_{i:02d}", era, w, p)
    ids = {p: f"pc3f_{i:02d}" for i, (_e, _w, p) in enumerate(pick, 1)}
    rows = c.execute(f"select page_path, layer_id, role, v_layer_kind, tone_enabled from L where role in {ORDER_ROLES} order by 1, cast(layer_id as int)").fetchall()
    rows = [r for r in rows if r[0] in ids]
    with open(os.path.join(OUT, "pc_order3_layers_20261208.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["page_id", "page_path", "layer_id", "role", "v_layer_kind", "tone_enabled"])
        for r in rows: wr.writerow([ids[r[0]], *r])
    print("層", len(rows), collections.Counter(r[2] for r in rows))
    for i in ids.values():
        pass


if __name__ == "__main__":
    main()
