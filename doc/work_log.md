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

## 2026-12-04 段1 器具の点検 —— 手元の画は古い版(components に当たる)

- 抽出側の先の答え `inbox/reply_pc1_koma_masks_answers_20261203.md`: 8 近傍・>= 128・bbox [x0,y0,x1,y1)・上端→左端 / `dataset_koma_all` は `components`、作り直しは `components_offset` / vector_polygon 476/477 在り(無い1層は作者確認の空テンプレート)、`no_row` 118 は ol の 29頁で画なし / 約 367MB、写し走行中
- `tools/panel_cut/pc1_mask_to_panels.py`(手元 ako6・ako7 245枚): **`components` と 245/245 で 0 違い、`components_offset` とは 238/245**(食い違い 7 は全部作り直した層)
  - **結果を見た後に直したこと(名前を付けて)**: 初版は棒を `components_offset` だけにしていて 7層で止まった。登録の棒は「両方に照らし、画が当たる列と 0 違い」なので登録どおりに戻し、作り直した 34層(offset 11 / zlib 23)は手元の画が古いとして `stale_local_reextracted` で落とした。両方の数を上に印字
  - 行: 333塊 / 207フォルダー / 58頁(見える 300・非表示 33)。塊の面積の最小 128,118画素、中央 4,329,668 —— 小片は 0(下限は置かない)
- 34層の新しい版を census に頼んだ(`outbox/note_pc_census_order1_stale34_20261204.md`、写し基盤)。便1 で手元の 245 を外したので、どこからも来ないため
- 残り(登録の段1): 非表示のフォルダーを含む頁を原寸の切り出しでユーザーに見せる

## 2026-12-04 PC02 決定論のコマの表を全頁に

- 便1(`data/census/pc1_koma_masks_20261204/`)・便1b(34層、`data/census/pc1b_stale34_20261204/`)が届いた。登録 `doc/pc02_register_folder_panels_all_20261204.md` を書いてから走らせた
  - 走行の経過(名前を付けて): 1回目は便1b が届いたので止めた(出力は読んでいない)/ 2回目は `area_offset_db` がベクターの行で空で落ちた / 3回目は器具の表の空の面積 218行で落ちた。照合先を抽出側の器具の表 `koma_rebuild_20261029.csv`(+`_offset4_`)に替えたことは登録に追補した。数を見たのは4回目だけ
- 器具 `tools/panel_cut/pc2_folder_panels.py` → `data/pc2/pc2_folder_panels_20261204.jsonl`(追跡外)
  - **`folder_mask` 6,665層は全部 `components_offset` と 0 違い**(便1 6,420 + 便1b 34 + 手元 211)。塊 9,681: 見える 8,736(5,734フォルダー・1,765頁)/ 非表示 945(927フォルダー・851頁)。全部 2023b より前
  - **`vector_polygon` 476層: 合う 428 / 合わない 48**(2023b 以降 31・前 17)。合わない 48 は全部、PNG の方が塊が多く面積が小さい(器具の表は枠線の太さまで塗った形に見える)。PNG を数えた値は抽出側の点検の表と同じ。納品の「476枚とも一致」と食い違う → census に問い `outbox/note_pc_census_vector48_mismatch_20261204.md`。返事まで行を作らない
  - 見える `vector_polygon`: 2023b 以降 1,725塊 / 355フォルダー / 332頁、より前(2022b など)255塊 / 55頁
  - 落とした画なし: 119(ol 118 + 空テンプレート 1)。全部 255 の画 1(skima11、非表示)
  - 塊の面積の最小: `folder_mask` 25,600(10 万未満 5)/ `vector_polygon` 405(1万未満 1)—— 下限は置いていない。小さいものは目で見る候補
  - 見える塊の数/頁(folder_mask)は 4〜6 が多い(358/374/323頁)。1 は 80頁
  - 注意: 2022b と 2023b、2024 と 2024b に同じ頁名の行がある(4th・ako3B・hamlabi …)—— 版の重複は census の領分。平均・合算はしていない
- **訂正(同じ日、census `inbox/reply_pc_vector48_mismatch_20261204.md`)**: 48層の食い違いは**この木の器具の誤り**。器具の表は1層に2行(`method` = polygon / bbox)で、辞書を後の bbox の行で上書きしていた。上の「器具の表は枠線の太さまで塗った形に見える」も誤り(bbox は外接矩形で塗った形。線は面積に入らない)。polygon の行に絞って走らせ直した(5回目):
  - **`vector_polygon` 476 / 476 が 0 違い**(塊の数と面積まで。形は照らせない)。見える塊: 2023b 以降 1,847 / 386フォルダー / **362頁 = 2023b 以降のフォルダーの在る頁の全部(残り 1 は all_hidden)**、より前 323 / 84 / 72頁。非表示 24塊
  - `folder_mask` は前と同じ(6,665層 0 違い)。落としたのは画の無い 119 だけ
  - 結果 `data/pc2/pc2_folder_panels_20261204.jsonl` は上書きされた(4回目の版は残していない)
