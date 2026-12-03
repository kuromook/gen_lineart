# Track PC (panel-cut) 作業ログ

## 2026-12-03 開設(基盤が書いた。まだ誰も座っていない)

- ユーザーの決定で開設。引き継ぎは `doc/initial_notice.md`。基盤の方針の便3本を `inbox/` に写した

## 2026-12-03 夜 着席・登録 PC01・段0 選別・便1 を census へ

- 通達4本と census の層の表を読んだ。提案(段0・段1 → 便1 マスク → 便2 層の試し約30頁 → 便3 R5 検証約50頁)にユーザー「ok」
- 登録 `doc/pc01_register_deterministic_cut_20261203.md`(段0 記述・棒なし / 段1 器具の点検 = 手元 ako6・ako7 の 245枚・65頁で DB の塊と 0 違い)
- 段0 `tools/panel_cut/pc0_select.py`(層の表 sha は census の SHA256SUMS、構造 DB 断面 2026-11-29)。フォルダー層 7,768 の印(上から最初): `hidden` 1,439(全部 2023b より前。印なしなら ok 927 / 塊0 512)/ `mask_unreadable` 477(2023b 以降 390・前 87)/ `no_row` 118 / ok 5,734。`components` と `_offset` の食い違い 162層
  - **塊 0 の 512層は全部が非表示** —— 「新しい CSP で塊を持たない」ではなかった
  - 頁(2,674): `det_ready` 1,765(全部 2023b より前、うち非表示のフォルダーも在る 857)/ `all_hidden` 447(前 446・後 1。illustration 75 など)/ `mask_unreadable` 434(後 362 = 2023b 以降の全頁・前 72)/ `no_row` 28
  - **2023b 以降の決定論の道は `vector_polygon` だけ**
- 便1 `outbox/note_pc_census_order1_koma_masks_20261203.md` と追補 `…_addendum_…`(問い2 を「mask_unreadable 477層の vector_polygon」に直した)を census へ、写し基盤。census を起こした
- 段1 は census の返事(連結の近さ 4/8)待ち。登録どおり、定義を確かめる前は走らせない
- 22:59 census の返事 `inbox/reply_pc_order1_koma_masks_20261203.md`: **便1 は抽出側に発注済み**(ユーザー 12-03「発注する」)。PNG 6,420枚・2,253頁(外した: 手元 245 / 塊0 で非表示 508)。`mask_unreadable` 477・`no_row` 118 の `vector_polygon` の画は在れば写し。問い1・3・4 も抽出側へ、**3(連結 4/8)は先に答えだけ返す**よう頼んである
  - コマの表の形に同意。足す列 `source`(どの便・どのファイル)・`connectivity`(4/8)。置き場は census の別 duckdb
- 段1 は連結の近さの答え待ちのまま
