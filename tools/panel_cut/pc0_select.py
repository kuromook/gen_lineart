"""PC01 段0: 決定論で切れる頁の選別(記述。棒なし)。登録 doc/pc01_register_deterministic_cut_20261203.md

入力: census の層の表(panel_cut_layers_20261203.csv)+ 構造 DB の koma_frames(読むだけ)。
出力: data/pc0/pc0_folders_20261203.csv(フォルダー1層1行)、data/pc0/pc0_pages_20261203.csv(頁1行)。
落とした理由は全部数えて印字する(規律9)。hidden は落とさず印だけ。
"""
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ROOT / "data/census/panel_cut_layers_20261203/panel_cut_layers_20261203.csv"
DB = ROOT.parent / "census_db/manuscripts.duckdb"
OUT = ROOT / "data/pc0"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    c.execute(f"attach '{DB}' as s (read_only)")
    c.execute(f"create view L as select * from read_csv_auto('{LAYERS}', all_varchar=true)")
    c.execute("""
    create table F as
    select l.page_path, l."work" as wk, l.year_tag,
           case when l.year_tag >= '2023b' then '2023b+' else 'pre2023b' end as era,
           l.layer_id::bigint as layer_id,
           (l.self_shown = '1' and l.ancestors_shown = '1') as visible,
           k.page_path is not null as has_row, k.error, k.file,
           k.n_components_offset as nc, k.area_offset as area,
           k.components_offset::varchar as comps, (k.components::varchar is distinct from k.components_offset::varchar) as comp_differs,
           k.reextracted_offset,
           case when k.page_path is null then 'no_row'
                when k.error is not null then 'mask_unreadable'
                when not (l.self_shown = '1' and l.ancestors_shown = '1') then 'hidden'
                when k.n_components_offset = 0 then 'empty_mask'
                else 'ok' end as mark
    from L l left join s.koma_frames k on k.page_path = l.page_path and k.layer_id = l.layer_id::bigint
    where l.role = 'koma_folder'""")
    # 頁: 見えるフォルダーで判定。理由は登録の順(no_row > mask_unreadable > empty_mask)、見えるフォルダーが無ければ all_hidden
    c.execute("""
    create table P as
    select page_path, any_value(wk) wk, any_value(year_tag) year_tag, any_value(era) era,
           count(*) n_folders, sum(visible::int) n_visible, sum((mark='hidden')::int) n_hidden,
           sum(case when mark='ok' then nc else 0 end) n_comp_ok,
           case when sum(visible::int) = 0 then 'all_hidden'
                when bool_or(mark='no_row') then 'no_row'
                when bool_or(mark='mask_unreadable') then 'mask_unreadable'
                when bool_or(mark='empty_mask') then 'empty_mask'
                else 'det_ready' end as page_mark
    from F group by page_path""")
    c.execute(f"copy (select * from F order by page_path, layer_id) to '{OUT}/pc0_folders_20261203.csv' (header)")
    c.execute(f"copy (select * from P order by page_path) to '{OUT}/pc0_pages_20261203.csv' (header)")

    def show(title, q):
        print(f"\n[{title}]")
        for r in c.execute(q).fetchall():
            print("   ", " | ".join(str(x) for x in r))

    print("PC01 段0 選別(記述・棒なし)")
    show("フォルダー層の印 × 年代(層数)", "select mark, era, count(*) from F group by all order by 1,2")
    show("hidden の内訳: 印を付けなかったら何だったか(層数)",
         """select case when not has_row then 'no_row' when error is not null then 'mask_unreadable'
                        when nc=0 then 'empty_mask' else 'ok' end, count(*) from F where mark='hidden' group by 1 order by 1""")
    show("components と components_offset が食い違う層(行の在るもの)", "select count(*) from F where has_row and comp_differs")
    show("頁の印 × 年代(頁数)", "select page_mark, era, count(*) from P group by all order by 1,2")
    show("det_ready の頁: 見えるフォルダー数の分布 × 年代", "select era, n_visible, count(*) from P where page_mark='det_ready' group by all order by 1,2")
    show("det_ready の頁に hidden のフォルダーも在る(頁数 × 年代)", "select era, count(*) from P where page_mark='det_ready' and n_hidden>0 group by 1 order by 1")
    show("ok のフォルダーの塊の数 × 年代(層数)", "select era, nc, count(*) from F where mark='ok' group by all order by 1,2")
    show("作品ごと(年代, 作品, 頁, det_ready, empty_mask, mask_unreadable, no_row, all_hidden)",
         """select era, wk, count(*), sum((page_mark='det_ready')::int), sum((page_mark='empty_mask')::int),
                   sum((page_mark='mask_unreadable')::int), sum((page_mark='no_row')::int), sum((page_mark='all_hidden')::int)
            from P group by all order by 1, 3 desc""")
    print(f"\n→ {OUT}/pc0_folders_20261203.csv, pc0_pages_20261203.csv(追跡外)")


if __name__ == "__main__":
    main()
