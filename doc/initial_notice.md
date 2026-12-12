# Track PC: コマを切り出す —— 決定論で取れるときはコマの情報から、取れないときは推して

ブランチ `panel-cut` / 作成 2026-12-03(**ユーザーが決定**)/ `foundation` の `9c6cfc6` から
文書はこの2本だけ: このファイル(引き継ぎ。短く保つ。履歴を溜めない)と `doc/work_log.md`(時系列)。
**この tree の `doc/CURRENT.md` と `CLAUDE.md` は branch 時点の凍結物。読むなら `../lineart/` の方。**

## 立場と問い(短く。発端の逐語は work_log 12-03)

- **この木**: 頁 → コマ → 面(コマ ∩ 塗りの島)を切り出す器具と表を作る。コマ枠フォルダーの頁は決定論で、ラスタ・線画に描かれた枠は推して。**陰影か面かの判定は R、表の正本は census**(`../census_db/census_panels.duckdb` を ATTACH。`panels_v1`・`panels_v2`・`text_boxes_v1`)
- ユーザー 12-03:「決定論的にやれる場合はコマの情報からそのまま切り出しをつくる　コマレイヤがラスタで明確でない場合に推測してコマを見つけ切り出すのも切り出し用トラックの役目」

## 条例

**上位法**(写しは置かない): 規律は `../lineart/doc/CURRENT.md § Working Discipline`、運用と第1条は `../lineart/CLAUDE.md`。

1. **決定論の行と推した行を混ぜない。** 表に「どう得たか」(例 `folder_mask` / `vector_polygon` / 推しの版)を必ず書き、推した行は名前に推しと書く。推しは版を足していき、決定論の行を上書きしない。撤回しない(規律10)
2. **推しを規則にする前に、作者の分け方を再現すると示す**(規律13)。決定論で取れる頁を正解源にした的中と取りこぼしを、作者の目視で確かめた値と並べて印字する。**コマ枠フォルダーのマスクは作者のコマそのものではない**(複製した非表示のフォルダーがある。10-29 の層137)—— 正解源として使うなら、そう使える理由を書く
3. **選別は測定**(規律9): 落とした頁・コマ・島を理由別に数えて印字する。面の下限の大きさなど借りた定数は役割ごとに引き直す
4. **母集団も棒の一部。** 年代(2023b 以降は鉛筆漫画が多く別枠 —— ユーザー 11-22)・作品で行を分け、平均しない。ユーザー 12-03「現在よくあつかっている以外の作品のページにも対象をひろげたほうがよい」—— 広げるなら走る前に登録する。**ComicStudio(.cpg)は .clip 系と表を分ける**(ユーザー 12-12)。**2023b 以降の鉛筆漫画・.cpg のコマは panels_v2 に無い** —— 入れるなら走る前に登録
5. **原稿の情報の列は自分で作らない** —— 列は census が持つ。新しい画・列は census 経由で抽出側へ、**ユーザーの承認の後**。**この木から抽出側へ直接頼まない**
6. **原稿由来の納品物は `data/` 配下。`.gitignore` 済み、絶対にコミットしない。** 原稿の画素を含む画像と重みは許可表に在るものだけ追跡。**許可表に Claude は自分で足さない。重みを公開する前にユーザーの承認**(自分の枝の push も)。恒久除外の頁(census の `author_exclusions.csv`)は門で落とし、中身を出さない
7. **絵の判定は作者が決める**(規律6)。疑わしいときは原寸の切り出し。聞き取りは20行の試しから、**作者に渡す前にユーザーの承認**。大きな画の便は30問以下
8. **push はこの木が自分でやる**。Python は `../lineart/venv/bin/python`。GPU は1枚、出す前に `nvidia-smi`
9. **起こす**: 便を置いたら `ListAgents` で引いて `SendMessage` 1行(`../lineart/CLAUDE.md §4`)。相手に用がある便だけ

## いまの表(数は出所の sha と一緒に。全部 `data/` で追跡外)

- コマの表 v2: `data/pc10/panel_table_v2_20261205.jsonl`(11,875行、sha e4c2346d…)= census `panels_v2`。2023b 以降は推しなし
- 字の箱(モノローグの枠)の表 v1: census `text_boxes_v1`(226行、sha f46af8e8…)。規則は PC14(作者 20/20・19/20)
- 面の表 v1b: `data/pc16/face_table_v1b_20261212.jsonl`(sha a3ebb12d…、v1 `face_table_v1_20261210.jsonl` 563,220行は書き換えていない)。census の中身が同じ頁 v2 の keep を列で持つ。保留の頁(keep 空)の面は落とさず印 —— 数は追補3 の印字(work_log 12-12)
- R へ渡したもの: R4 第1・2便の面の切り出し(`data/pc17/r4_batch{1,2}_crops/`)、R4d の縁の列(`data/pc17/r4d_edge_columns/`、sha e8ac807d…)

## 待っているもの・次の一手

1. **PC18(入れ子のコマ、登録 `doc/pc18_register_nested_panels_20261211.md` 追補4b まで)**: 外側 117 は作者の答えがそろった。内側は写しの古くない方を外して 55(`data/pc18/check4/b{1,2,3}/`、器具 `pc18d_inner_rulings.py`)。**便1(23)を 12-13 に作者へ(画面 8765、答え `data/pc18/pc18d_b1_answers.jsonl`)。便2・3 は1便ずつユーザーの承認**。そろったら追補2・4・4b の当て方でコマの表 v3(v2 は上書きしない)→ 面の表を引き直し、前後の数を名前つきで → census へ。**「keep 空・kept_by 空」は組の外とは限らない(写しの組も入る)** —— `page_file_copies` の `earliest_in_group` と合わせて引く
   - 聞き取りの画面: `../lineart-layer-sort/tools/ui/interview_server.py <q.json> --answers <jsonl> --lan --port 8765`、点検 `verify_answers.py`。止めるのは `ps -eo pid,comm,args` で python に絞って kill(pkill -f は自分に当たる)
2. **ComicStudio(.cpg)のコマの表**: 基盤の順番 `inbox/note_all_cpg_separation_order_20261212.md`。PC19 済み。**PC20 は登録済み・器具はまだ**(`doc/pc20_register_hkr_frames_from_lineart_20261213.md`、ユーザー 12-13「すすむ」)—— 開発は PC19 の 20頁だけ、棒は見ていない 20頁
3. **bakugi(PC21、`doc/pc21_register_bakugi_scope_20261213.md`、ユーザー 12-13「扱う」)**: 母集団 594(写しの規則で 1,486 から)。20頁の画素の発注を census に依頼(`note_pc_census_bakugi_order_20_pages_20261213.md`、抽出側への発注はユーザーの承認を census が取る)。届いたら PC19 と同じ形の聞き取り。**extract4game は企画の外・法体系の外**(ユーザー 12-13)—— 表・画を渡すかは毎回ユーザーに聞く
4. **R の便**: R4・R4d の返事待ち(R が答えと合わせる)。保留の頁の面 b2_22・b2_26 の扱いは R

## 材料(在りか)

- **Track Q のラスタのコマ枠の成果(R5 で一区切り、11-24)**: `../lineart-layer-exclusion/doc/panel_frames_from_frame_layer_results_20261124.md`(まとめ)と `doc/q12_…`〜`doc/q27_…` の登録・追補。器具 `tools/exclusion/q25_r5.py` の `arm_R5`(依存 `q13_panels`・`q16_rotate_join`・`q18_r2`・`q23_r3`)。ユーザー 11-24「censusにもコマ抽出をやるときはr5を使うよう通達」。ユーザーの方法(長方形の破片は 180° 回す・端点をつなぐ)と作業手順(全体の長方形 → 横に2〜5分割(横のノドが太い)→ 縦・斜め)。**白を区切る方式はユーザーのイメージ違い**
- **census のコマ枠のマスク**: 構造 DB の `koma_frames`。10-29 に組み直し、空でない 6,557行を既知の値と 0 違いで再現(罠 T149)。**新しい版の CSP で保存し直した頁はコマのマスクの塊を持たない**(2022b〜2024c に多い)—— 抽出側は枠のベクターの多角形 + `LayerMaskOffset` で代える(`rebuild_koma_masks.py`、`drawn_from` = `vector_polygon`)
- **Track L の材料**(`../lineart-fill-region`、画は `data/`): 他作品 20頁の線画・塗りつぶし層のマスク・トーンのマスク・コマ(`data/census/l_enclosed_fill_20_20261203/`、層の一覧つき)/ その面 1,088(`results/l45_faces_other_works_20261203.json`、器具 `tools/evaluation/l45_faces_other_works_20261203.py` —— 層 ∩ コマの島、>= 6,000)/ 頁探しの表(線画と塗りが別の頁 2,097 / 7,386、`data/census/l_enclosed_fill_pages_20261203/`)。**作者の裁定 20面と聞き取りは R へ**
  - 注意: トーンのマスクはざらついたブラシの所が多く、1層が数千の島に割れる(6,000 未満の小片が 20頁で 230,982)。トーンのマスク 301 / 438 が全部 0。塗りつぶし層 28 / 81 はマスクが全面 255(範囲は塗り自体)
  - **a v12 はトーンを全部外す**(初版の規則「列:tone_enabled」)—— ユーザーの決定「線で囲われたトーンの面は対象」とぶつかる。**この木の便では a の門を掛けない**(census への方針に書いた)。a の規則を変えるかは LS とユーザー
- 基盤の昔の仕事: 2026-08 の panel-layer 抽出(5ソース 1,489タイル、psd_line_v2 で再帰 X-Y カットの再現率 72%)と別クローン `lineart-panel-generation`
- 作者の過去の答えは基盤 `doc/work_log.md` に逐語 —— 聞き返す前に grep
