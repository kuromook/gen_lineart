---
name: census-absence-claim
description: Use before writing or replying that something is absent from census — 「census に無い」, 「0頁」, 「載っていない」, 「見当たらない」, not in census, no rows — for a work, page, layer or panel.
---

# 「census に無い」と言う前に(条件規則。PC の案、ユーザー承認 2026-12-13)

1. **引いた表を全部、名で書く。** 候補: 構造 DB の `pages`・`layers`・`koma_frames` / ComicStudio の `cs_v3` / `census_panels.duckdb` の各表(`panels_v2`・`text_boxes_v1` など)/ `external_pages_v1`(出力の版の控え、母集団の外)/ census の `sources.py` の一覧
2. **.clip 系と .cpg 系は別の表**(ユーザー 10-30・12-12)。片方だけを引いて「無い」と言わない
3. 母集団(9,653頁)の外に置いた台帳もある。「母集団に無い」と「census に無い」を分けて書く
4. 迷えば census に聞く(原稿の情報は census の領分、基本法 §4)
5. 実例: 12-12、HKR・戦国アリスを .clip の構造 DB だけで引いて「census に 0頁」と書いた。実際は cs_v3 に 58頁・490頁・430頁が在った(PC)
