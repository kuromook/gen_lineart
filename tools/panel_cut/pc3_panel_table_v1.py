"""PC03: census へ渡すコマの表 v1。登録 doc/pc03_register_panel_table_v1_rulings_20261204.md

PC02 の行に作者の裁定3つ(hidden / mosaic / monologue_under_text)の印を付ける。行は消さない。
"""
import hashlib
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT.parent / "census_db/manuscripts.duckdb"
PC2 = ROOT / "data/pc2/pc2_folder_panels_20261204.jsonl"
OUT = ROOT / "data/pc3"
INSTRUMENT = "pc3_panel_table_v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    c.execute(f"attach '{DB}' as s (read_only)")
    c.execute(f"create table R as select r.*, k.name as kname from read_json_auto('{PC2}') r "
              "join s.koma_frames k on k.page_path = r.page_path and k.layer_id = r.layer_id")
    c.execute("""create table T as with recursive up(page_path, layer_id, anc) as (
        select page_path, layer_id, parent_id from s.layers where parent_id is not null
        union all select u.page_path, u.layer_id, l.parent_id from up u
          join s.layers l on l.page_path = u.page_path and l.layer_id = u.anc where l.parent_id is not null)
      select distinct u.page_path, u.layer_id from up u join s.layers a on a.page_path = u.page_path and a.layer_id = u.anc
      where lower(a.name) = 'text'""")
    c.execute("""create table V as select r.*,
        r.kname like '%モザイク%' as is_mosaic,
        exists(select 1 from T t where t.page_path = r.page_path and t.layer_id = r.layer_id) as under_text,
        case when r.hidden then 'hidden'
             when r.kname like '%モザイク%' then 'mosaic'
             when exists(select 1 from T t where t.page_path = r.page_path and t.layer_id = r.layer_id) then 'monologue_under_text'
             else null end as excluded
      from R r""")

    def show(t, q):
        print(f"\n[{t}]")
        for row in c.execute(q).fetchall():
            print("   ", " | ".join(str(x) for x in row))

    print("PC03 コマの表 v1(作者の裁定3つ)")
    show("理由(最初に当たったもの)× how × 年代: 塊 / フォルダー / 頁",
         "select coalesce(excluded, '(残る)'), how, era, count(*), count(distinct (page_path, layer_id)), count(distinct page_path) from V group by all order by 1, 2, 3")
    show("重なり: hidden × mosaic × under_text(塊)",
         "select hidden, is_mosaic, under_text, count(*) from V group by all order by all")
    show("前後: 頁ごとの残るコマ(how × 年代)。前 = PC02 の見える塊が1つ以上の頁",
         """select how, era, count(distinct page_path) filter (where not hidden) as before_pages,
                   count(distinct page_path) filter (where excluded is null) as after_pages,
                   count(*) filter (where not hidden) as before_rows, count(*) filter (where excluded is null) as after_rows
            from V group by all order by 1, 2""")
    show("残るコマが 0 になった頁(前は見える塊があった)の理由",
         """select excluded, count(distinct page_path) from V v where not hidden and page_path not in
              (select page_path from V where excluded is null) group by 1""")
    show("作品ごと(年代, 作品, 残る塊, 残る頁, mosaic で落ちた塊, text 下で落ちた塊)",
         """select era, work, count(*) filter (where excluded is null), count(distinct page_path) filter (where excluded is null),
                   count(*) filter (where excluded = 'mosaic'), count(*) filter (where excluded = 'monologue_under_text')
            from V group by all order by 1, 3 desc""")

    out = OUT / "panel_table_v1_20261204.jsonl"
    rows = c.execute("select * exclude (is_mosaic, under_text) from V order by page_path, layer_id, comp_idx").fetchall()
    cols = [d[0] for d in c.description]
    with open(out, "w") as f:
        for r in rows:
            d = dict(zip(cols, r))
            d["instrument_v1"] = INSTRUMENT
            f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT / "SHA256SUMS").write_text(f"{h}  {out.name}\n")
    print(f"\n→ {out}  行 {len(rows)}  sha256 {h}")


if __name__ == "__main__":
    main()
