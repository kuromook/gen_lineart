"""集計の材料と、その出所。

**供給元から取った数は、ここで誰かが測るまで、測った者の名を帯びる**(T132)。
だからこの表は「どの数を誰が測ったか」を列に持つ。`measured_by` を空にしてはいけない。
"""

# 供給元が報告した数。**ここでは測っていない。** 再測するには DB 側の材料が要る
# (列 `needs` にそれを書く。足りないものは基盤経由で抽出側へ依頼する)
SUPPLIER_REPORTED = [
    dict(
        key="db_files",
        predicate="構造 DB の `pages` 行 = 原稿ファイル(.clip 7,667 + .lip 1,986)",
        n_pages=9653, n_layers=None,
        measured_by="抽出側(um350)", as_of="2026-10-26",
        needs="",   # **満たされた**(便 n1 が年 × 形式の頁数を持ってきた)。
        # **D ドライブの棚卸しの発注は `other_drive_files` の行に在る** ——
        # **その母集団についての依頼なので、そちらが `needs` の正本である**(条例8)
        satisfied_when=("source", "pages_by_year_all"),
        caveat="ファイル数。**異なり数とは別の量**(T96 の形)。"
               "**年 × 形式の行は `population_by_format.csv`** —— "
               "**`.lip` 1,986頁もこの 9,653 に入っている**"
               "(作者の決定 2026-10-27)。"
               "**【2026-10-30 作者】母集団は F ドライブだけである** —— "
               "**もう1台のドライブの札 2025 / 2025b に原稿が在るが、"
               "構造 DB にも 9,653 にも入っていない**(行は `other_drive_files`)。"
               "**C ドライブの札 2026 は作者が対象外と決めた**"
               "(「まだ製作中のものが多い」)。"
               "**「数を知らない」と「入れないと決めた」を同じ扱いにしない**",
    ),
    dict(
        key="db_distinct",
        predicate="sha256 で重複を畳んだ異なり数(.clip 6,194 + .lip 1,224)",
        n_pages=7418, n_layers=None,
        measured_by="census track(2026-10-26 に全 9,653 行から数え直した)",
        as_of="2026-10-26",
        needs="",   # **満たされた。** `request9` の sha256 で測れた
        satisfied_when=("source", "file_sha256"),
        caveat="**ファイル 9,653 と異なり 7,418 は同じ母集団の別の量。**並べて書く。"
               "**ハッシュは抽出側が計算した列**なので、先方の読みが違えば同じく違う",
    ),
    dict(
        key="clip_files",
        predicate="`.clip` ファイルのみ 7,667(異なり 6,194)。"
                  "**重複の3つの量はこの母集団の数**",
        n_pages=7667, n_layers=None,
        measured_by="抽出側(um350)/ 重複は census track が数え直した",
        as_of="2026-10-26",
        needs="",   # **満たされた**(2026-10-31、6札の納品。読みは事前登録どおり)
        satisfied_when=("source_prefix", "ink_darkness_stage2"),
        caveat="**7,667 − 6,194 を「複製の数」と名乗らない** —— "
               "余り 1,473 / 双子を持つファイル 2,458 / 塊 985 は**3つの別の量**",
    ),
    dict(
        key="db_layers",
        predicate="構造 DB の `layers` 行のうち **`.clip` の分**。"
                  "**437,561 と同じ走行の数**(便 n2、2026-10-27)",
        n_pages=None, n_layers=312898,
        measured_by="抽出側(um350)/ census track が依頼8 の表から数え直した",
        as_of="2026-10-27",
        needs="",   # **満たされた。** 便 n2 が同じ走行の形式ごとの数を持ってきた
        satisfied_when=("source", "clip_only_layers"),
        caveat="**数は前の走行と同じ 312,898 だが、同じ数であることは同じ走行であることでは"
               "ない** —— 便 n2 で**同じ走行の数として取り直した**(抽出側の言明: "
               "この DB を作り直したとき `.clip` の層の数は変わっていない)。"
               "**これで `437,561 − 312,898` を使わずに `.lip` の 124,663 が言える** —— "
               "`A − B` は量ではなく手続きなので、**同じ走行の形式ごとの数として来るまで"
               "待った。** 形式ごとの行は `population_by_format.csv`",
    ),
]

# ここで読める CSV。行は自分で数える(ただし **供給元の配列から数えているので、
# 供給元の集計と一致しても独立な確認ではない** —— 転記の一致である。T132)
LOCAL_CSV = [
    dict(
        key="brushstyle_patternstyle_pages",
        path="inbox/clip_brushstyle_patternstyle_pages_20261103.csv",
        predicate="**形式に `PatternStyle` が残っている頁**(頁ごと1行、9,648行。`.clip` 7,662 は測定、"
                  "`.lip` 1,986 は開けたかだけ)。**④の同定ではない**",
        supplier="抽出側(um350。作業用の器具、commit なし)", as_of="2026-11-03",
        caveat="**sha256 検証済み。** **公開表は `census/pattern_style_pages.csv`** —— "
               "**供給元の合計と全部一致、構造 DB の `vector_objects > 0` の数と `.clip` 全頁で一致。** "
               "**納品の `n_vector_layers` はコマ枠の層を含む**(構造 DB の `n_vector_layers` は外す)",
    ),
    dict(
        key="l1_layer_bbox",
        path="inbox/census_l1_layer_bbox_20261104.csv",
        predicate="**線画の層(墨の濃さの層別 L1)の描かれた画素の範囲**(1行1層、49,786層・1,724頁。恒久除外の頁の 14層を落とした)",
        supplier="抽出側(um350。器具 `measure_layer_extent.py` `e13cf72`)", as_of="2026-11-04",
        caveat="**sha256 は便の先頭16桁と一致。** **公開表は `census/l1_layer_extent.csv`** —— "
               "**鍵の集合は墨の濃さの表から引き直して一致、`n_px_alpha_gt0` は 49,784層で一致**(違う2層は1段目の表が古い側)",
    ),
    dict(
        key="face_layer_alpha_mask",
        path="inbox/census_face_layer_alpha_mask_20261104.csv",
        predicate="**面の層の本体のアルファとマスクの面の値**(1行1層 × 面、189,974行・1,724頁)",
        supplier="抽出側(um350。器具 `measure_layer_extent.py` `e13cf72`)", as_of="2026-11-04",
        caveat="**sha256 は便の先頭16桁と一致。** **公開表は `census/face_binary_alpha.csv`** —— "
               "**マスクは `mask_cover_request3_v2`、本体は `faint_alpha_905_v2` と重なる層で全部一致。** "
               "**形式5 の本体は調査中**",
    ),
    dict(
        key="zlib_affected",
        path="inbox/zlib_affected_layers_20261101.csv",
        predicate="**zlib の頭を取り違えて画素を失っていた (頁, 層, 面)** —— "
                  "1,273行 / 本体 586層・マスク 687層 / 944頁 / 1,545ブロック",
        supplier="抽出側(um350)", as_of="2026-11-01",
        caveat="**sha256 検証済み。** **全 `.clip` 7,663頁の走査で、読めなかった頁は 0。** "
               "**取り違えたブロックは 74バイト目から読むと全部読めた**(読めないもの 0)—— "
               "**だから直した読み手で取り戻せる。** "
               "**この集計の材料への当たりは `census/reader_defect.csv`** —— "
               "**主結論の母集団(L1 形式2 の 40,323層)で本体に当たる層は 0**",
    ),
    dict(
        key="zlib_scan_pages",
        path="inbox/zlib_scan_pages_20261101.csv",
        predicate="**全 7,663頁の走査の集計**(取り違えの無い頁も入っている)",
        supplier="抽出側(um350)", as_of="2026-11-01",
        caveat="**sha256 検証済み。** **帰無値の側の表である** —— "
               "**当たらなかった頁も行として在る**ので、"
               "**「944頁」を母集団なしに引用しない**(12.3%)。"
               "**こちらで合計を引き直した**: ブロック 1,545 / 当たった頁 944(一致)",
    ),
    dict(
        key="occ_v2_still_unread",
        path="inbox/occ_v2_still_unread_mono_20261101.csv",
        predicate="**遮蔽の `_v2` でもまだ空のまま残った 28層(27頁)**",
        supplier="抽出側(um350)", as_of="2026-11-01",
        caveat="**sha256 検証済み。** **既知セルとして使っている** —— "
               "**抽出側は「28層は全部 zlib の取り違えだった」と書いた。"
               "こちらで影響表に当てて 28/28 を確かめた**(`reader_defect.csv`)。"
               "**遮蔽そのものは基盤の領分**で、この集計は被覆を1列も持っていない",
    ),
    dict(
        key="req3_layer_kind",
        path="inbox/f_request3_layer_kind_rendered_v2_20261102.csv",
        predicate="依頼3の872頁の、**フォルダー以外の全層**(種別×描画×drawn_ratio)",
        supplier="抽出側(um350。器具 `config/b1_rebuild/layer_kind.py`)", as_of="2026-11-02",
        caveat="**【2026-11-02】`_v2` に替えた**(読み手の2つの直し `a1131bc` の後の作り直し)。**前の版は撤回しない** —— **動いた行は全部、直しか宣言された理由で説明が付き、供給元の数と一致した**(`material_versions.csv`)。"
               "**`drawn_ratio` が 988行、`v_layer_kind` が other → raster に 1,276行動いた** —— "
               "**後者は読み手の直しではなく 10-26 17:57 の構造 DB の変更**(`layer_type = 3` を raster と数える)。"
               "**フォルダー層は入っていない。** 層数を added33 の `n_layers` と比べない",
    ),
    dict(
        key="body_initcolor",
        path="inbox/body_initcolor_delivered_20261026.csv",
        predicate="トーン・グラデ・ベタの**本体の InitColor**(1層1行、2,095層)",
        supplier="抽出側(um350)", as_of="2026-10-26",
        satisfies="body_initcolor",
        caveat="**1層1行なのでここで測れる。** `set` 列に作品名が入るので"
               "**段 A では種類に畳む**(畳んだ世代の数を印字する)",
    ),
    dict(
        key="file_sha256",
        path="inbox/request9_file_sha256_all_20261026.csv",
        predicate="**全 9,653 ファイルの `page_path + sha256`**(1ファイル1行)",
        supplier="抽出側(um350)", as_of="2026-10-26",
        caveat="**これで異なり数と重複の3つの量がここで測れる。** ただし"
               "**ハッシュそのものは抽出側が計算した** —— 先方の読みが違えば同じく違う",
    ),
    dict(
        key="req3_body_blocks",
        path="inbox/faint_alpha_905_v2_20261102.csv",
        predicate="905頁の `body_init` / `body_blocks` / `body_stored` と"
                  "**アルファ≥1 の比**(62,105層。依頼3の 56,576層を全部含む)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**【2026-11-02】`_v2` に替えた**(読み手の2つの直し `a1131bc` の後の作り直し)。**前の版は撤回しない** —— **動いた行は全部、直しか宣言された理由で説明が付き、供給元の数と一致した**(`material_versions.csv`)。"
               "**動いたのは 1,060行で全部増える向き**(1ビット 971 / 取り違え 89)。"
               "**薄い画素の数 `alpha_1_25_px` が動いたのは 15行だけ**。"
               "**依頼3の3列がこれで埋まった** —— 下限の層が何層かを計数できる。"
               "**併せて `drawn_ratio` の閾 26 が落としている薄い画素が見える**",
    ),
    dict(
        key="grad_v1_v2_map",
        path="inbox/grad_v1_v2_layer_map_20261026.csv",
        predicate="グラデ v1/v2 の**層ごとの対応**(258層)",
        supplier="抽出側(um350)", as_of="2026-10-26",
        caveat="**層を鍵にした突き合わせはこれが無いとできない** —— "
               "PNG の名前は頁の中の順番を encode している",
    ),
    dict(
        key="layer_names_all",
        path="inbox/census_r7_layer_names_20261027.csv",
        predicate="**全数の層名**(16,241 の異なる名前 / 437,561層)。"
                  "`is_folder`・年の範囲・種類の内訳・親の名前の異なり数つき",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**これで名前側が全数に届いた。** だが"
               "**素性側(画素の分布)は8頁しか届かない** —— "
               "**両面が一致したと言える範囲は8頁で、名前側の数は全数である。**"
               "**同じ行に並べない。** そして**フォルダーの行を含む**"
               "(`黒消し` は層では0件、フォルダーで 609)",
    ),
    dict(
        key="layer_structure_all",
        path="inbox/census_r8_layer_structure_20261027.csv",
        predicate="**全数の層の構造**(437,561層の `parent_id`/`order_in_parent`/"
                  "`ancestors`/`composite`/`clip`/`visibility`/`opacity`/`z_global`)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**`z_global` の向きは供給元が v2 で訂正した**(v1 は逆。CSV は正しかった)"
               " —— **こちらでは兄弟の `order_in_parent` との一致でしか確かめていない。**"
               "**画素は入っていない**ので、**何を隠しているかは測れない**"
               "(手前に在ることは重なっていることではない)",
    ),
    dict(
        key="pages_by_year_all",
        path="inbox/census_n1_pages_by_year_20261027.csv",
        predicate="**全数の年 × 形式の頁数**(9,653頁 = `.clip` 7,667 + `.lip` 1,986。22行)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**頁の数はこの便だけが持っている** —— 依頼8 の表は**層の在る頁**しか"
               "持たないので、**読めなかった 4頁(`.clip`)がそこには出てこない。**"
               "`n_pages` と `n_pages_with_layers` は**別の列**にしてある(T138)",
    ),
    dict(
        key="clip_only_layers",
        path="inbox/census_n2_layers_by_format_20261027.csv",
        predicate="**同じ走行の形式ごとの層数**(`.clip` 312,898 / `.lip` 124,663。"
                  "どちらもフォルダーを含む)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**行はここから出していない** —— 年の次元が無いので、"
               "`population_by_format.csv` の行は依頼8 の表から数えて、"
               "**この便とは突き合わせだけをする。** "
               "**同じ DB の同じ走行なので、一致は一致であって独立な確認ではない**(T132)",
    ),
    dict(
        key="lip_layers",
        path="inbox/census_n4_lip_layers_20261027.csv",
        predicate="**`.lip` の層の表**(124,663層 / 1,986頁。"
                  "`v_layer_kind`・`layer_type`・`rendered`)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**`rendered` は全行が空** —— 抽出側の言明は"
               "**「描けなかったのではなく、描いていない」。**"
               "**走行のたびに全行を数えて確かめている**(言明と中身の突き合わせ)。"
               "**この便の層の属性は依頼8 の表にも在る**ので、"
               "**行はこの便から出さず、突き合わせに使う**(T132)",
    ),
    dict(
        key="added33_structure",
        path="inbox/pages_added33_structure_20261026.csv",
        predicate="後から入った33頁の構造(層数・フォルダー数・画布・dpi)",
        supplier="抽出側(um350)", as_of="2026-10-26",
        caveat="**`canvas_unit` 列が無い。** 行ごとに mm か px かを決められない(T126)"
               " —— **単位は便 n5(`canvas_px`)で決まった**(2026-10-28)",
    ),
    dict(
        key="mask_cover_request3",
        path="inbox/mask_cover_request3_20261026.csv",
        predicate="依頼3のマスクの被覆(**16,273行・766頁。フォルダーの行を 1,839 含む**)",
        supplier="抽出側(um350)", as_of="2026-10-26",
        caveat="**原点を 0 に置いて読んでいた** —— **ずれていた 383行(55頁)は "
               "2026-10-30 の便で差し替えた**(鍵で上書き。この便は書き替えていない)。"
               "**2026-10-29 まで「便にその列が無いので、ずれている層の数はこの材料では"
               "測れない」と書いていたのは誤り** —— 足りなかったのは列ではなく読み方で、"
               "**器具が毎走行で数を印字する**。"
               "**依頼3の層の便はフォルダーを落としているが、この便は含む** —— "
               "**層数を2つの便の間で引き算しない**(T138)",
    ),
    dict(
        key="mask_cover_maskorigin",
        path="inbox/mask_cover_request3_maskorigin55_20261030.csv",
        predicate="**原点を直して測り直したマスクの被覆**"
                  "(1,501行・55頁。**合計が 0 でない層を持つ頁の全部**)",
        supplier="抽出側(um350。器具 `1d3909a`)", as_of="2026-10-30",
        caveat="**古い便を書き替えず、鍵(`page_path`,`layer_id`)で差し替える** —— "
               "**値が動いたのは 383行で、「合計が 0 でない層」と一致した**"
               "(鍵が増えた行 0。**一致しなければ直しが別のことをしている印**)。"
               "**この便は 55頁しか無い** —— **766頁の表と行数を比べない**(T138)",
    ),
    dict(
        key="mask_cover_request3_v2",
        path="inbox/mask_cover_request3_v2_20261102.csv",
        predicate="依頼3のマスクの被覆の `_v2`(**16,273行・766頁。元の版 + 10-30 の原点の直し + "
                  "11-02 の読み手の直し**)",
        supplier="抽出側(um350。器具は元と同じ `list_mask_cover.py`)", as_of="2026-11-02",
        caveat="**動いたのは 113行**(取り違え 99 + 1ビットのマスク 14)。**元の版と原点の直しの便は"
               "そのまま読み、重ねた結果とこの便を鍵で突き合わせてから、この便の値を表に使う** —— "
               "**10-30 の差し替えの印字(383行)は残す。** "
               "**取り違えで被覆が減った 59行は全部初期値 255、増えた 32行は全部初期値 0**(抽出側の実測) —— "
               "**読めなかったブロックは初期値のまま数えられていた**",
    ),
    dict(
        key="canvas_px",
        path="inbox/census_n5_added33_canvas_20261027.csv",
        predicate="33頁の `canvas_unit` と**画素の画布**(`v_canvas_px_w/h`)",
        supplier="抽出側(um350)", as_of="2026-10-27",
        caveat="**宣言(`canvas_unit`)と量(画素)は別の側である** —— "
               "**両方で確かめた**(`mm / 25.4 * dpi` が実測の画素と一致するか)。"
               "**2頁は `canvas_unit` が空**で、px と読んだのは**読みであって宣言ではない**",
    ),
    dict(
        key="ink_darkness_stage1",
        path="inbox/ink_darkness_stage1_20261030.csv",
        predicate="**墨の濃さの1段目**(1行1層、4,063層)。"
                  "**縮小も白点正規化もしない層の実体**",
        supplier="抽出側(um350)", as_of="2026-10-30",
        caveat='**墨の濃さの1段目**(6フォルダー / L1 3,773層・C1 288・C2 2)。**sha256 検証済み。** **1行1層、縮小も白点正規化もしない層の実体。** 畳んだ表は `ink_darkness_stage1.csv`。**作品名とフォルダーの対応は未確定**(そもそも1対1に決まらなかったので候補を全部測ってある。5作品のうち1つは構造 DB の外に在り未測定(名前は便にのみ書く))。**既知セルは2つとも素直に立っていない** —— C1 は W1 の用紙 91層が全面純黒(抽出側が「読み違いの可能性。不明」と明記)、C2 は該当2層が純黒でない。**主結論は画素形式2の 3,284層だけで引き直しても動かない**(純黒 0.8637 対 0.8503)',
    ),
    dict(
        key="work_arcs_readback",
        path="inbox/work_arcs_20261030.csv",
        predicate="**編の表を DB に入れた後の書き戻し**(42組)。"
                  "**こちらが送った配分と突き合わせるための材料**",
        supplier="抽出側(um350)", as_of="2026-10-30",
        caveat="**これは新しい測定ではなく、送ったものの書き戻しである** —— "
               "**一致しても「DB が正しい」ではなく「転記が合っている」**(T132)。"
               "**こちらで引き直したのは鍵の集合・編の値・`source_sha256`**"
               "(`tools/census/arcs.py`。食い違い 0)。"
               "**先方の照合**(42組が全部 `pages` に当たる / 頁数も一致 / "
               "ビュー `v_page_arc` の行 2,359)**は引き直していない** —— "
               "**作業木の外の断面(2026-10-26)に `work_arcs` は無い**(条例5)",
    ),
    dict(
        key="ink_darkness_stage2_2015",
        path="inbox/ink_darkness_stage2_2015_20261031.csv",
        predicate="**墨の濃さの2段目、札 2015**(1行1層、111層)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="ink_darkness_stage2_2016",
        path="inbox/ink_darkness_stage2_2016_20261031.csv",
        predicate="**墨の濃さの2段目、札 2016**(1行1層、11,318層)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="ink_darkness_stage2_2017",
        path="inbox/ink_darkness_stage2_2017_20261031.csv",
        predicate="**墨の濃さの2段目、札 2017**(1行1層、19,344層)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="ink_darkness_stage2_2018",
        path="inbox/ink_darkness_stage2_2018_20261031.csv",
        predicate="**墨の濃さの2段目、札 2018**(1行1層、9,098層)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="ink_darkness_stage2_2019",
        path="inbox/ink_darkness_stage2_2019_v2_20261102.csv",
        predicate="**墨の濃さの2段目、札 2019**(1行1層、6,124層)。"
                  "**【2026-11-02】`_v2` に替えた** —— **動いたのは形式5 の `線画` 2層だけ**"
                  "(すでに「調査中」で外してある側。**主結論の母集団は1行も動いていない**)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="ink_darkness_stage2_2019b",
        path="inbox/ink_darkness_stage2_2019b_20261031.csv",
        predicate="**墨の濃さの2段目、札 2019b**(1行1層、2,470層)",
        supplier="抽出側(um350。器具 `38f2859`。**1段目と1文字も変えていない**)",
        as_of="2026-10-31",
        caveat="**6札に分かれて届いた1つの納品の一部** —— "
               "**ファイルごとに行数を比べない。札ごとに作品の数が違う**(T138)。"
               "**sha256 検証済み。** 畳んだ表は `ink_darkness_stage2.csv`",
    ),
    dict(
        key="mono_1bit_affected_layers",
        path="inbox/mono_1bit_affected_layers_20261031.csv",
        predicate="**1ビットの層を空として読んでいたため、どの納品で層が落ちていたか**"
                  "(1行1層。`page_path`/`layer_id`/`layer_name`/`v_layer_kind`/"
                  "`formats`/`n_px_alpha_1bit`)",
        supplier="抽出側(um350。読み手 `clip_render.py` `1927ece`)",
        as_of="2026-10-31",
        caveat="**census の墨の濃さには影響しない**(先方が測り直して確かめた)—— "
               "**2段目のモノクロ層 185行のうち 181行は1ビット対応後もブロックが全部空"
               "(本当に画素が無い。名前はどれも Blender の層)、残り4行は形式2 で読めていた。** "
               "**効いているのは遮蔽の全数計測(10-28、基盤)** —— "
               "**遮る層のうち 6,274層・2,777頁を空として数えていた。** "
               "**`_v2` は 2026-11-01 に届いた** —— **`empty` → `ok` が 6,538層、"
               "被覆が変わった層が約2万で全部増える向き(減った層は 0)。"
               "だから「低めに出ている」の但し書きはこの表では消えた**(先方の言明)。"
               "**ただし 27頁の 28層は `_v2` でも空のままで、この一覧からも漏れていた** ——"
               "**【11-03】先方が数え直した「一覧の漏れ 81層・76頁」は、下の 81層と同じ層である** —— "
               "**census が鍵で引いた: 抜き取り(本体)に在って一覧に無い層 81・76頁、81層とも本体に取り違えが在り、"
               "一覧に在って抜き取りに無い層 0。** **この一覧で1ビットの層を数えると 81層少なく出る**"
               "(先方: 11-02 以降の作り直しには効かない)。"
               "**一覧を作った走査で 81層が展開エラーになっていた"
               "(影響は 6,506層・2,777頁ではなく 6,587層・2,804頁)。"
               "28層は全部 zlib の頭の取り違えで、こちらで 28/28 を確かめた**"
               "(`reader_defect.csv` の既知セル)。"
               "**この集計は遮蔽の被覆を1列も持っていない**(写しだけ)",
    ),
    dict(
        key="other_drive_inventory",
        path="inbox/d_drive_file_sha256_20261031.csv",
        predicate="**もう1台のドライブの 1,185 ファイルの `sha256`**"
                  "(`.clip` 1,085 / `.lip` 100。読み取り誤り 0)",
        supplier="抽出側(um350。器具は依頼9 と同じ `hash_clip_files.py`)",
        as_of="2026-10-31",
        caveat="**ファイル全体のバイト列の hash だけ。** "
               "**`.clip` も `.lip` も、SQLite としても画像としても開いていない**"
               "(先方の言明)。**だから層も頁も構造も、この材料には無い。** "
               "**突き合わせはこちらでやった**(`tools/census/other_drive.py`)—— "
               "**母集団に双子を持つファイル 385 / 異なり 245。** "
               "**同じ絵かどうかには届かない**(描き直しは別の hash)",
    ),
]

# **届いているが、まだこの集計に入っていない便。**
#
# **これを書く理由**: 「数が無い」には2つ在る —— **材料が無い**のと
# **材料は在るが誰も入れていない**。`needs` の欄は前者を指すので、
# **後者をそこに混ぜると「頼んである」と読まれる。** 別の列に出す。
ARRIVED_NOT_INTEGRATED = [
    dict(path="data/census_full/q40d/q40_draw30_images_check_20261210.csv",
         what="Q40 の画の納品(抽出側、12-10): 頁の合成画 30 と層の画 30、描けなかった 0。sha 61 OK、鍵は発注と同じ順、30層の描いた画素の数・表示・マスクは census の画素の表と 0 違い。Track Q の木へ写した",
         why_not_yet="Q の目視用の画で、census は画を開かず列にしない。白一色に見える層は 0 で灰の地の版は無い。2頁は頁の画も層の画も sha が同じで、census の中身が同じ頁 v1 で同じ組(バイトは違う)"),
    dict(path="data/census_full/panel_cut/pc16_faces/face_table_v1_20261210.jsonl",
         what="コマの中の塗りの面の表 v1(Track PC の受け渡し 12-10、sha256 照合済み): 塗りの層の領域とコマの塊の交わりの 8連結、層ごと、面積の下限なし。563,220面・27頁(より前 515,702 / 2023b 以降 47,518。トーン 306,803 / 塗りつぶし層 247,729 / 名前の推しの墨の塗り 8,688)。鍵の重複 0。中身が同じ組の印は census の中身が同じ頁 v1 の組と一致",
         why_not_yet="置いただけで census の表には統合していない(載せ方は別に決める)。作者の目視 20面で棒(18 以上が ○)に届かず ○ 9。マスクは書かれていない。陰影か面かの列は無い(R の持ち分)"),
    dict(path="data/census_full/panel_cut/pc16_faces/pc16_author_answers_20261210.csv",
         what="コマの中の面 20 の作者の答え(PC の聞き取り 12-10)に census の層の役を並べた表: ○ 9 / その他「陰影」 8 / 割れている 1 / その他「線」 1 / 分からない 1。名前の推しの墨の塗りの層は聞いた 1面で作者が「線」と答えた。器具は tools/census の面 20 の作者の答え",
         why_not_yet="問いは面の切り方で、陰影かは聞いていない(陰影は自由記入で出た)。○ は陰影でないことを意味しない。聞いた面は年代で寄せた 20 で、役ごとの数は割合として引用しない"),
    dict(path="data/census_full/content_same/content_same_hearing_20261210.csv",
         what="中身が同じ頁 v1 の作者の聞き取りの試し(基盤の依頼、ユーザー 12-10「作者に20組で問う」「作者に問う」): 門の試し 20組(描いた層の数の境の前後、各組の最も古い札と最も新しい札の2頁)と同点の試し 20組(描いた層 5 以上の 12組全部と 5 未満から 8組)。83頁。器具は tools/census の中身が同じ頁の聞き取り",
         why_not_yet="作者にはまだ渡していない(画が届いた後、ユーザーの承認を取る)。同点の 5 未満から足す組は候補 4頁以下に絞った(初回の走行で1問に収まらない組を見て足した門、外した組 12)。描けない層を含む組 11 は落とさず印"),
    dict(path="outbox/content_same_hearing_images_order_20261210.csv",
         what="中身が同じ頁の聞き取りの試しの頁の合成画の発注(ユーザーの承認 2026-12-10): 83頁、層の画は無し",
         why_not_yet="発注した。届いていない"),
    dict(path="data/census_full/content_same_pages_v1_20261210.csv",
         what="中身が同じでバイトが違う頁の組 v1(census の案、基盤の通達・ユーザー 12-10「作らせる」): census の画素の表から頁の署名(画布の px・全層の id・描画の状態・描いた画素の数・外枠)を作り、そろう頁を組にした。署名を持つ .clip 7,662頁、組 975(頁 3,123)、うちバイトの違う頁を含む組 137(頁 1,015)。既知の2組はそろい、バイト同一の組で署名が割れたもの 0。器具は tools/census の中身が同じ頁 v1",
         why_not_yet="案で、作者に定義を確かめていない。名前は使わず、そろわない頁を別の中身とは言わない。描いた層が少ない署名は紙と枠だけの空の型紙の頁を束ねる(描いた層 5 未満の組 51)。最も後ろの年代札に相異なるバイトが2つ以上在り、札で新しい方が決まらない組 49。門と扱いは基盤・ユーザーへ上げた。.lip は画素が無いので対象外"),
    dict(path="outbox/q40_draw30_images_order_20261210.csv",
         what="Q40 の画の発注(Track Q の頼み、ユーザーの承認 2026-12-10): 名前 effect の30層の頁の合成画 30 と層の画 30(60行)。census の表と照らして食い違い 0(恒久除外 0・写しの遅い方 0・作者の札の在る層 0・30層とも名前 effect の層の一覧に在り、ラスタ・表示・マスクなし・描いた画素 > 0)",
         why_not_yet="発注した。12-10 に届いた(納品の行を見よ)。薄い層 5 には白一色に見えれば灰の地の版も頼んだが、白一色に見える層は 0 だった"),
    dict(path="data/census_full/q31/q_effect_author_labels_v2_20261210.csv",
         what="名前 effect の層の作者の札の表 v2(Track Q の頼み、ユーザー 12-10): v1 の 83行に Q34 の作者の答え 20行(渡し漏れ)と、その写しの組の遅い方への写し 6行を足した 109行。Q34 の札: 描き文字・動きの線 13 / 効果線 4 / その他 2 / 分からない 1。鍵は Q34 の画の一覧と名前 effect の層の一覧に全行在り、他の作者の札の表と重ならない",
         why_not_yet="v1 は書き換えず残した。群に寄せて引いた行なので割合として引用しない。Q34 の層は名前の裁定の表・背面処理の推測の列と重ならないので、それらの作者の札の上書きの列は変わらない"),
    dict(path="data/census_full/kk/back_proc_s1_guess_layers_v2_20261210.csv",
         what="背面処理の推測の列 S1 の v2(Track Q の頼み 12-10): 477層に、作者の札が在れば作者の区分が勝つ列を足した。推測のまま 455 / 作者も背面処理 20 / 作者は効果線 2",
         why_not_yet="v1 は書き換えず残した。規則は名前の裁定の表 v2 と同じ(作者の札が裁定・推測に勝つ)。下地がフォルダーのクリッピングの層は定義の外のまま(登録の後に母集団を動かさない)"),
    dict(path="data/census_full/kk/q39_author_labels_20261210.csv",
         what="背面処理の名前の外の層の作者の札(Q39、Track Q の表 30行、ユーザー 12-10): ボタンのまま 背面処理のトーン 16 / その他 11 / 分からない 3。区分の列はユーザーの決定(トーンとベタを同じ区分に)で 背面処理 20 / その他 7 / 分からない 3。鍵は Q39 の画の一覧に全行在り、他の作者の札の表・名前の裁定 v2 と重ならない",
         why_not_yet="作者の札で推測の列ではない。群に寄せて引いた行(推測の当たり 20・覗き 10)なので割合として引用しない"),
    dict(path="data/census_full/kk/back_proc_s1_guess_layers_20261210.csv",
         what="背面処理の推測の列 S1(推測、ユーザー 12-10「推測の列として載せる」): .clip のラスタのクリッピングの層で、下地の白・層の純黒・頁に占める割合の3つの門を通る層 477(クリッピングの層 13,210 から、落ちた理由は器具が印字)。恒久除外 0・写しの遅い方 45・名前の裁定 v2 の層 253・作者の札の在る層 22 に印。Q の母集団に絞った 205層は Q の一覧と集合が一致",
         why_not_yet="推測で作者の札ではない。作者の20行で 16/20(棒ちょうど)、ベタを含めると 20/20(区分の決定の後の読み)。2020 年以降は4行しか確かめていない。登録の前に名前の裁定の層を見て引いた線。.lip は画素が無いので対象外。覗きの10行に背面処理 0。作者が効果線と答えた層が 2 当たっている。名前の裁定の表とは別の列で足さない"),
    dict(path="data/census_full/q39d/q39_draw30_images_check_20261209.csv",
         what="Q39 の名前の外の30層の画 60枚(頁30・層30)と対応表。sha 61 OK・鍵の順 60/60・ファイルの集合一致、非表示の印は census の画素の表と 30/30、層の画素数は 29/29 一致、自身のマスクを持つ1層はマスク後の数が census のマスク ≥ 128 の数と一致。クリッピングの4列を足した便で、自身がクリッピングの 25層とも層そのもの(下地の外まで)で描いた",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない。不透明度が満ちていない層 4。2頁は新しい版で保存し直したファイルで頁の画にコマ枠の線が無い"),
    dict(path="outbox/q39_draw30_images_order_20261209.csv",
         what="Q39 の画の発注(Track Q の頼み、ユーザーの承認 2026-12-09): 名前の外の30層の頁の合成画 30 と層の画 30(60行)。census の表と照らして食い違い 0(恒久除外 0・写しの遅い方 0・名前の裁定の表と重なる層 0・全層ラスタで描いた画素 > 0、非表示 1・自身のマスク 1)",
         why_not_yet="発注した。届いていない。クリッピングの層を下地で切り抜いて描いたかを対応表に書くよう頼んだ"),
    dict(path="data/census_full/kk/back_tone_name_rule_layers_v2_20261209.csv",
         what="背面処理(心理)のトーンの名前の裁定の表 v2(ユーザー 12-09「テキストの層は外す」、Track Q の頼み): フォルダーの直下の層から種類 text の 8層も除いた。6,238層(頁 1,592)。規則ごと: フォルダー 5,683 / 名前 401 / 両方 154",
         why_not_yet="v1 は書き換えず残した。落とした text の層 8 はどれも名前には当たらない。名前で引いた札で、作者が1層ずつ見た札ではない。Track Q の data/census へ写した"),
    dict(path="data/census_full/kk/back_tone_name_rule_layers_20261209.csv",
         what="背面処理(心理)のトーンの名前の裁定の表(Track Q の頼み、ユーザー 12-09): 7つの層名の完全一致、または .lip の同名のフォルダーの直下(2つの名前を除く)の、フォルダーでない層 6,246(頁 1,592、.clip 340・.lip 5,906)。規則ごと: フォルダー 5,691 / 名前 401 / 両方 154。器具は tools/census の背面処理のトーンの名前の裁定",
         why_not_yet="名前で引いた札で、作者が1層ずつ見た札ではない。フォルダーの直下で除いた2つの名前(242層)の扱いは別に決める。前方一致・空白違い・フォルダーで落ちた層は 0。Track Q の data/census へ写した"),
    dict(path="data/census_full/kk/kk_name_rule_layers_v2_20261209.csv",
         what="黒消しの名前の裁定の表 v2(Track Q の頼み、ユーザー 12-09「ok」): v1 の 1,405層に例外の印の3列を足した。名前の裁定の層に作者が1層ずつ答えた札があって食い違えば作者の札が勝つ。作者の札なし 1,387 / 作者も黒消し 17 / 例外 1(作者の札が別の種類)",
         why_not_yet="裁定そのものは変えず、v1 も残した。写しからの札は作者が見ていないので例外の根拠に使わない(写しの行で名前の裁定と重なる 1行は黒消しで一致)。Track Q の data/census へ写した"),
    dict(path="data/census_full/kk/kk_name_rule_layers_20261209.csv",
         what="黒消しの名前の裁定の表(Track Q の頼み、ユーザー 12-09): ユーザーの裁定(12-08)の7つの層名に完全一致する、フォルダーでない層 1,405(頁 322、.clip 711・.lip 694)。前方一致だけの 17層と完全一致のフォルダー 2 は落とした。器具は tools/census の黒消しの札(12-09)",
         why_not_yet="名前で引いた札で、作者が1層ずつ見た札ではないので作者の札の表とは別の表。作者の札と重なる 18層のうち 17層は作者も黒消し、1層は作者が別の札(下絵)。Track Q の data/census へ写した"),
    dict(path="data/census_full/kk/kk_author_labels_q36_q38_20261209.csv",
         what="名前の外の層の作者の札の列の続き(Q36〜Q38、Track Q の表 50行、ユーザー 12-09): Q36 26・Q37 19・Q38 5。黒消し 22 / 分からない 10 / その他 11 / 使っていない層・メモ 3 / どれでもない 3 / 描き文字・動きの線 1。列は Q35 の表と同じ。鍵は各登録の画の一覧に全行在り、Q35 の表・名前 effect の表と重ならない",
         why_not_yet="作者の札で推測の列ではない。群に寄せて引いた行なので割合として引用しない。名前 effect の表とは足さない。Q の見た後の規則は列にしない(新しい行で確かめていない)"),
    dict(path="data/census_full/kk/kk_author_labels_copies_20261209.csv",
         what="Q35〜Q38 の作者の札をバイトまで同じ写しの組の遅い方の頁へ写した行(ユーザー 12-09「写す」): 7行(写し先 7頁、元の頁 6・元の層 6)。写し先の同じ層の番号で層名が同じことを確かめた。札の頁はどれも組の最も早い頁",
         why_not_yet="写しからの札で作者は写し先を見ていない。バイトが違って中身が同じ組には写していない(中身で組む列も裁定も無い)。Q35 の行の説明の「写していない」は 12-07 時点の事実で、この表が後から足した"),
    dict(path="data/census_full/r3/r3f_images_stats_20261208/r3f_layer_stats_20261208.csv",
         what="R3f の画 165枚(頁7・候補の層79 × 2)と点検の表、候補の層79の統計量の表。sha 167 OK・鍵の順は2表とも一致、統計量の見出しは前の便とバイト単位で同じ、描いた画素数は census の画素の表と 79/79 一致",
         why_not_yet="Track R の材料(凍らせたしきい値を当てる)。census は画を開かず R の木へ写しただけで、列にはしない。ごく薄い層1"),
    dict(path="data/census_full/q38d/q38_ruling5_images_check_20261208.csv",
         what="Q38 の作者の裁定の5層の画 10枚(頁5・層5)と対応表。sha 11 OK・鍵の順 10/10、層の画素数と非表示の印は census の画素の表と 5/5 一致",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/panel_cut/pc3_layers/pc_order3_layers_images_check_20261208.csv",
         what="切り出しの track の便3: 29頁の画 1,082枚(頁29・線画583・墨25・塗りつぶしのマスク243・トーンのマスク202)と対応表 1,671行。空は画を作らず数えた(墨69・トーン520)。sha 1,083 OK・鍵の順 1,671/1,671、非表示の印・画素数・マスク ≥ 128 の数は census の画素の表と値の在る行で全部一致",
         why_not_yet="コマの中の面を切る器具の材料。census の表で層が読めなかった54層のマスクは便の値だけ。census の列にはしない"),
    dict(path="data/census_full/r3/r3f_layers_20261208.csv",
         what="R3f(Track R の依頼): 対 v6 から使った67頁・62作品フォルダーの外で頁を引き、候補の層の表を作った。門の後 65頁(7作品フォルダー、全部 s の層)→ 1作品1頁の上限で 7頁・層 284・候補 79。器具は tools/census の R3f",
         why_not_yet="登録の20頁に届かない(母集団が尽きた)。ユーザーの答え「7頁のまま進める」。画と統計量は 12-08 に発注して届いた(下の行)"),
    dict(path="outbox/pc_order3_layers_images_order_20261208.csv",
         what="切り出しの track の便3: 29頁の線画の層 583・塗りつぶし層のマスク 243・トーンのマスク 722・墨の塗りの層 94・頁の合成画 29(1,671行)。ユーザーの承認 2026-12-08。恒久除外 0・同じバイトの頁 0、a の門は掛けていない",
         why_not_yet="発注した。12-08 に届いた(下の行)。census の画素の表ではトーンのマスクが空 504・描けない 42、墨の塗りの画素 0 が 69、塗りつぶしの描けない 12 で、空の画が多い見込みだった"),
    dict(path="data/census_full/q37d/q37_draw30_images_check_20261208.csv",
         what="Q37 の作者の30行の画: 描いた18行(頁18・層18・白一色の灰の地3)・依頼元の取り下げで止めた12行。sha 41 OK・鍵の順 60/60、層の画素数と非表示の印は census の画素の表と 18/18 一致",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない。止める前に描いた使わない12行の画も入っている"),
    dict(path="data/census_full/q37xd/q37x_draw24_images_check_20261208.csv",
         what="Q37 の追加24行の画(頁24・層24・白一色の灰の地4)。sha 54 OK・鍵の順 48/48、層の画素数と非表示の印は census の画素の表と 24/24 一致",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない。別の名前の頁で画が同じ組が1つ(版の同定は作者に聞くまで決めない)"),
    dict(path="../lineart-panel-cut/data/pc15/text_box_table_v1_20261207.jsonl",
         what="字の箱の枠の表 v1(切り出しの track の受け渡し 12-07): 2023b 以降の字の箱の層の閉じた白い区画 226枠・78層(枠 0 の層 1)。census が鍵・層の集合・層の列・bbox・倍率・同じ画の組・マスクの在りかを照らして 0 違い、census の別の duckdb に text_boxes_v1 として載せた。器具は tools/census の字の箱の枠の表の点検",
         why_not_yet="区画そのものは画から測った値で census は組み直していない。区画の当て方の的中は作者の標本 19/20。吹き出しの区画も入りうる。規則の外れ1層(コマの枠)の行も残っている(author_check で印)。コマの表 v2 との重なりは照らしていない。同じ画の組を1つに数えると 140枠・49層"),
    dict(path="data/census_full/panel_cut/pc5_text_box_layers/pc_order5_text_box_layers_images_check_20261207.csv",
         what="切り出しの track の便5: 字の箱の層7の頁の画7と層の画7(14枚、倍率 0.291904)。sha 15行 OK・鍵の順 14/14、層の画素数は census の画素の表と 6/7 一致(違う1層はマスクの閾値の定めの違いで、差は申告された縁の画素の数と同じ)",
         why_not_yet="切り出しの track が字の箱の枠の表を作る材料。同じバイトの頁2組は画も同じ(版の同定は作者に聞くまで決めない)。census の列にはしない"),
    dict(path="data/census_full/panel_cut/pc14_text_box/text_box_layers_20261207.csv",
         what="字の箱の層(モノローグ・ナレーション・吹き出しの層)の列: 切り出しの track の規則(フォルダーでない層・名前がコマと番号・直の親の名前が決まった語)を census が構造 DB から組み直し 83層。作者の答え 20/20 の層を含む。器具は tools/census の字の箱の層",
         why_not_yet="名前と置き場の決定論の規則で、的中は 2023b 以降の20層の標本だけ。2023b より前の4層と取りこぼしは測っていない。12-07 に作者の裁定の列を足した: 字の箱 28層・規則の外れ1層(作者「コマの枠」。規則の列は書き換えない)・見ていない 54層"),
    dict(path="outbox/pc_order5_text_box_layers_images_order_20261207.csv",
         what="切り出しの track の便5: 字の箱の層のうち 2023b 以降で画が手元に無い7層の頁と層の画(14行)。ユーザーの承認 2026-12-07",
         why_not_yet="発注した。12-07 に届いた(下の行)。7層のうち2組は別の年のフォルダーの同じバイトの頁"),
    dict(path="data/census_full/q36d/q36_draw30_images_check_20261207.csv",
         what="Q36 の作者の30行の画 62枚(頁30・層30・白一色の2層の灰の地の版2)と対応表2つ。sha 64 OK・鍵の順 60/60、非表示の印は census の画素の表と 30/30、層の画素数は 26/30 一致",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない。自身のマスクを持つ4層はマスク後の画素数が census の表より 86〜319 多い。抽出側の答え(12-07): 画の便はマスク > 0、census の表はマスク ≥ 128 で、差は4層とも保存された画素のうちマスク 1〜127 の縁の数とぴったり同じ。定めの違いで、どちらの値も直さない"),
    dict(path="data/census_full/q35/q35_author_labels_20261207.csv",
         what="名前の外の層(Q35 の一覧の、名前の語で引かない層)の作者の札の列(Q35、Track Q の頼み、ユーザー 12-07): 作者の答え 19行。黒消し 7 / 分からない 6 / その他 5 / 効果線 1。器具は tools/census の Q35 の札",
         why_not_yet="作者の札で推測の列ではない。群に寄せて引いた行なので割合として引用しない。名前の語で引いた層の札の表とは母集団が違うので別の表にし、足さない。写しの組の遅い方への写しはしていない(組に入る頁 4)。Track Q の data/census へ写した"),
    dict(path="data/census_full/q35d/q35_draw20_images_check_20261206.csv",
         what="Q35 の作者の20行の画 40枚(頁20・層20)と対応表。sha 41 OK・鍵の順 40/40、層の画素数と非表示の印は census の画素の表と 20/20 一致。1層はマスクの外にしか画素が無く白一色",
         why_not_yet="Track Q の聞き取り用の画。census は画を開かず Q の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/q35/q35_20261206/q35_bar_timeout_layers_20261206.csv",
         what="Q35: 黒消しを名前の外で探す 49,017層の黒消しの形の列(5便)と灰の統計。sha 22行 OK、層の表2本とも鍵が一覧と同じ順で全行一致。黒消しの列は描いた 48,705・1層 300 秒の打ち切り 312(大きな層)、灰の統計は 49,017 とも描いた",
         why_not_yet="Q の材料。打ち切りの 312層の扱いは Q の判断待ち。抽出側の器具の直しは未コミット(値は変わらないと申告)。census の列にはしない"),
    dict(path="data/census_full/panel_cut/pc13_author_ruling/pc13_koma2_author_ruling_20261206.csv",
         what="切り出しの track が問うた8層の作者の裁定(8行、鍵 page_path・layer_id、8層とも字の箱の層)。鍵は便4 の層の一覧に8/8 在る",
         why_not_yet="裁定は8層だけで、ラスタのコマの名前の候補の他の層へは広げない。層の表の列にするかは、裁定の列の形を決めてから"),
    dict(path="data/census_full/panel_cut/pc4_frame_layers/pc_order4_frame_layers_images_check_20261206.csv",
         what="コマの表の便4: 頁の合成画 73 と枠の候補の層の画 74(147枚、倍率 0.291904 で頁と層が同じ)。sha 148行 OK、鍵の順 147/147、層の画素数は census の画素の表と 74/74 一致",
         why_not_yet="PC が R5 を当てる材料。頁の画にコマ枠の枠線が無い(保存の形式で塊が無い)・同じ sha の組あり(版の同定は作者に聞くまで決めない)。census の列にはしない"),
    dict(path="../lineart-panel-cut/data/pc10/panel_table_v2_20261205.jsonl",
         what="切り出しの track のコマの表 v2(11,875行)。v1 の全列が一致し、違いはマスクのファイルの在りかの起点 333行だけ。作者の裁定の列と推しの列を足した版。推しの門は census が列から当て直して集合が一致。census の別の duckdb に v2 として載せ、v1 は残した。器具は tools/census のコマの表 v2 の点検",
         why_not_yet="census の集計の表にはまだ出していない。字だけらしさの値は画から測った値で census は組み直していない。作者の裁定の 60行は、問うた行の表と作者の逐語から当て直して一致(12-06)"),
    dict(path="data/census_full/r3d_b2_images/r3d_b2_images_check_20261205.csv",
         what="R3d 2回目の画 472枚(頁8・候補の層232 × 2)と点検の表240行。抽出側の納品、sha 473 OK・鍵は発注と同じ順で一致",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/r3/r3_layer_stats_20261205/r3_layer_stats_20261205.csv",
         what="Track R の層ごとの描き方の統計量 1,704層(濃さ: α・灰・白に重ねた明るさの分位 / 線の形: 連結成分・骨格・太さ・升の被覆)。抽出側の納品、画は無し。sha OK・鍵は発注と同じ順で一致・縮小 0。census の画素の表と α > 0 と α ≥ 26 の画素の数が 1,704層とも一致、α の2値の表の当たる 832層と向きが合う",
         why_not_yet="R の印の手順の材料。census の集計の表にはまだ出していない"),
    dict(path="data/census_full/r3d_b1_images/r3d_b1_images_check_20261205.csv",
         what="R3d 1回目の画 477枚(頁9・候補の層234 × 2)と点検の表243行。抽出側の納品、sha 478 OK・鍵は発注と同じ順で一致",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/r3/r3d_layers_20261205.csv",
         what="Track R の R3d: 対 v6 の 1,726頁から門(過去の聞き取り 60・段2 20・R3c 20・使った作品フォルダー 1,318・使った50頁と中身の署名がそろう 4)で 304、層 s 15 / n 2(5 に足りない)を種4で引いた17頁(2便)と、その全層 1,426 の候補の表(候補 466)。署名は画布の大きさと候補の層の id と描いた画素の数で、既知の同じ中身の1組がそろうことを確かめた",
         why_not_yet="R が学ぶ腕を別の作品で測るための標本。画の発注は R がユーザーの承認を取ってから"),
    dict(path="data/census_full/panel_cut/pc2_previews/pc_order2_previews_check_20261204.csv",
         what="切り出しの track の便2: 頁の保存済みの縮小の合成画 1,733枚(既存の写し、変換なし)と点検の表 1,733行。抽出側の納品、sha 1,734 OK・鍵は発注と同じ順で一致・寸法は全部一致・読めない 0。同じバイト列の組 299(654頁)は版の同定に使わない",
         why_not_yet="切り出しの track の器具の材料。census は画を開かず写しただけで、列にはしない"),
    dict(path="data/census_full/r3c_b2_images/r3c_b2_images_check_20261204.csv",
         what="R3c 2回目の画 500枚(頁10・候補の層245 × 2)と点検の表255行。抽出側の納品、sha 501 OK・鍵は発注と同じ順で一致。1頁は段2 の1頁と中身が同じと抽出側が言明、ファイルの sha は違う(版の同定は作者に問う)",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/r3c_b1_images/r3c_b1_images_check_20261204.csv",
         what="R3c 1回目の画 484枚(頁10・候補の層237 × 2)と点検の表247行。抽出側の納品、sha 485 OK・鍵は発注と同じ順で一致",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/panel_cut/panel_table_v1_20261204.jsonl",
         what="Track PC のコマの表 v1(塊 11,875行、除外の理由つき)。census が構造 DB の塊の記録・納品の点検の表・sha の控えから画を開かずに組み直して 0 違いを確かめ、作業木の外の census の duckdb(構造 DB の隣)に載せた。器具は tools/census のコマの表の組み直し",
         why_not_yet="census の集計の表にはまだ出していない。ベクターの画の塊ごとの外接矩形は独立の材料が無く照らせていない"),
    dict(path="data/census_full/r3/r3c_layers_20261204.csv",
         what="Track R の R3c: 対 v6 の 1,726頁から門(過去の聞き取り 60・段2 の20頁・段1 と段2 の作品フォルダー 809)で 837、層 s 15 / n 5 を種3で引いた20頁(2便)と、その全層 1,656 の候補の表(候補 482)。段1 の層の表 v3(2列の足し)も同じ器具",
         why_not_yet="R が学ぶ腕を別の作品で測るための標本。画の発注は R がユーザーの承認を取ってから"),
    dict(path="data/census_full/r3_stage2_b2_images/r3_stage2_b2_images_check_20261203.csv",
         what="R3 段2 2回目の画 670枚(頁10・候補の層330 × 2)と点検の表340行。抽出側の納品、sha 672 OK・鍵の集合は発注と一致(行の並びは違う)",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/panel_cut/pc1b_stale34/pc_order1b_stale34_check_20261204.csv",
         what="切り出しの track の便1 の足し: 作り直した 34層のコマのマスクの新しい版(既存の写し)と点検の表。sha 36 OK・鍵は発注と一致",
         why_not_yet="コマの表(census の別の duckdb)へは、切り出しの track の結果を census が組み直して 0 違いを確かめてから載せる"),
    dict(path="data/census_full/panel_cut/pc1_koma_masks/pc_order1_koma_masks_check_20261203.csv",
         what="切り出しの track の便1: コマ枠フォルダーのマスクの画 6,420(既存の写し)とベクターで代えた画 476、点検の表 7,015行。抽出側の納品、sha 6,898 OK・鍵は発注と一致",
         why_not_yet="コマの表(census の別の duckdb)へは、切り出しの track の結果を census が組み直して 0 違いを確かめてから載せる"),
    dict(path="data/census_full/panel_cut/panel_cut_layers_20261203.csv",
         what="切り出しの track へ渡す層の表: コマ枠フォルダー・ラスタのコマの名前の候補・塗りつぶし層・トーン・墨の塗りの名前の推し・線画の名前の推し(7,654頁、139,921層)。器具は tools/census の切り出しの層の表",
         why_not_yet="登録情報から取り出しただけで同定ではない。推しの列は名前による。a v12 の門は掛けていない。コマの表は別の duckdb に置く予定で中身はまだ無い。ラスタのコマの名前の候補は、ベクターのコマが在る頁の74層(便4)で、正解のコマの縁の 3px 以内に層の墨が在る割合が74層とも 0.1 未満(切り出しの track の測り、結果を見た後に足したもの)。枠の層ではない見込みだが中身は作者の答え待ちで、列は書き換えない。12-06 作者の答え: そのうち乱数で選んだ8層(raster 4・vector 4)は8層とも字の箱の層(モノローグ・ナレーションの枠、1層だけ吹き出しが混じる)。残る66層は作者が見ていない。12-10 作者の答え(面の聞き取り): 墨の塗りの名前の推しの層のうち聞いた1層の面を作者は「線」と答えた(推しの外れ 1/1、聞いたのは1層だけ)。列は書き換えず、答えは面 20 の作者の答えの表に在る"),
    dict(path="data/census_full/l_fill/l_enclosed_fill_20_delivery/l_enclosed_fill_20_check_20261203.csv",
         what="Track L の20頁: 線画の層の画 445・塗りつぶし層とトーンのマスク 519・コマのマスク 69・層の一覧 20。抽出側の納品、sha 1,054 OK・鍵は発注と一致",
         why_not_yet="L の目視用の画。census は画を開かず L の木へ写しただけで、列にはしない"),
    dict(path="data/census_full/l_fill/l_enclosed_fill_pages_20261203.csv",
         what="Track L の依頼: 線画の層(名前の当て方)と塗りつぶし層・トーンが別の層に分かれた頁の数え上げ(7,386頁、分かれた頁 2,097)。器具は tools/census の L の数え上げ",
         why_not_yet="既にある列を頁ごとに束ねただけで同定ではない。塗りの層は構造の種別でベタの同定ではなく、a v12 はトーンを全部外す(門は掛けていない)"),
    dict(path="data/census_full/r3_stage2_b1_images/r3_stage2_b1_images_check_20261202.csv",
         what="R3 段2 1回目の画 370枚(頁10・候補の層180 × 2)と点検の表190行。抽出側の納品、sha 371 OK・鍵は発注と一致",
         why_not_yet="Track R の聞き取り用の画。census は画を開かず R の木へ写しただけで、列にはしない"),
    dict(path='data/census_full/r3/r3_stage2_layers_20261201.csv',
         what='Track R の R3 段2: 対 v6 の 1,726頁から門(過去の聞き取り 60、段1 の10頁を含む)で 1,666、層 s 15 / n 5 を種2で引いた20頁(2便)と、その全層 1,666 の候補の表(候補 510)',
         why_not_yet='R が画面を作る。画の発注は R がユーザーの承認を取ってから'),
    dict(path='data/census_full/r3/r3_sketch_set_pages_20261201.csv',
         what='Track R の問い合わせ(R3): 対 v6 の 1,726頁で、下絵の束ねのフォルダーを持つ頁と、その配下の層を数えた。持つ頁 1,599、配下の候補 4,053(非表示 4 千弱)。器具は tools/census の R3 の数え上げ',
         why_not_yet='数えただけで規則にしていない(規律13)。的中と取りこぼしは R が段2 の作者の答えで示す'),
    dict(path='data/census_full/cs_v3/cpg_a_verdict_v4_20261201.csv',
         what='Track LS の .cpg a 判定 v4(ユーザー決定 12-01): v3 90,145 に名前の聞き取りで「よい」とされた4つの名前の .cra 7,518 を足して 97,663 / 216,622。census が組み直して 0 違い、v1〜v3 は v3 の表と同じ',
         why_not_yet='census の表には入れない(LS が正本)。.cpg の発注の門をこれから a_cpg_v4=1 に替える'),
    dict(path='data/census_full/cs_name/cpg_name_hearing_sample_images_table_20261201.csv',
         what='.cpg 名前の聞き取りの見本の絵 114枚(38層 × 3)と表。抽出側から、sha 115行 OK・鍵 38 一致。Track LS の data/ へ写した。濃度 0 のトーンは合成で灰 128(16頁・37層)',
         why_not_yet='LS が画面で作者に聞く。census は絵を開かない'),
    dict(path='data/census_full/cs_v3/cpg_name_hearing_round1_v2_samples_PRIVATE_20261130.csv',
         what='Track LS の .cpg 名前の聞き取り第1回の見本の層 38(a v3 の札なし)。census が抽出側へ1層3枚の絵を発注した(ユーザー承認 12-01)。濃度 0 のトーンは見える灰で描く直しを含む',
         why_not_yet='絵はまだ届いていない。届いたら sha を確かめて LS へ写す'),
    dict(path='data/census_full/r3_stage1_images/r3_stage1_images_check_20261130.csv',
         what='R3 段1 の画 502枚(頁 10 + 候補 246層 × 2)と点検の表。抽出側から、sha 503行 OK・ファイル名 502 が発注と一致。Track R の data/ へ写した。vector の層は描画用ミップマップから描いた',
         why_not_yet='R が画面で作者に聞く。census は画を開かない'),
    dict(path='inbox/note_census_r3_stage1_images_order_20261130.md',
         what='Track R の R3 段1 の画の依頼: 10頁 × 1枚 + 候補 246層 × 2枚 = 502枚。ユーザー承認(R の問いは計256枚と書いていたので census が数を直して問い直した)。抽出側へ発注した',
         why_not_yet='画はまだ届いていない。届いたら sha を確かめて R へ写す'),
    dict(path='data/census_full/r3/r3_stage1_layers_v2_20261130.csv',
         what='R3 段1 の候補の層の表 v2: 候補の種別を raster か vector に広げた(Track R の返事、登録 追補1)。10頁は前と一致、候補 244 → 246(1頁で vector 2層)。前の表は残す',
         why_not_yet='R が画面を作る。画の発注は R がユーザーの承認を取ってから'),
    dict(path='data/census_full/r3/r3_stage1_layers_20261130.csv',
         what='Track R の R3 段1: 対 v6 の 1,726頁から門(恒久除外 0・a v12 で頁ごと 0・過去の聞き取り 50)で 1,676、層 a/b 各5頁を種1で引いた10頁と、その全層 803 の候補の表(候補 244)。tools/census/r3_stage1_pages.py',
         why_not_yet='R が画面を作る。画の発注は R がユーザーの承認を取ってから。R の note の母集団 1,742 と 16 違い、出所を R に問うた'),
    dict(path='data/census_full/cs_spot/cpg_a_v3_spotcheck_images_table_20261130.csv',
         what='.cpg a v3 の抜き取り目視の絵 196枚(49層 × 4: 層だけ・頁の合成・札の層を抜いた合成・縮小画)。抽出側から、sha 197行 OK・鍵 49 一致。Track LS の data/ へ写した',
         why_not_yet='目視は LS の画面で作者かユーザーが行う。census は絵を開かず、判定の点検の結果は LS から返る'),
    dict(path='data/census_full/cs_v3/cpg_a_v3_spotcheck_sample_PRIVATE_20261130.csv',
         what='Track LS の .cpg a v3 の抜き取り目視の49層(判定の理由5組と札なし2組、各7層)。census が抽出側へ1層4枚の絵を発注した(ユーザー承認、11-30)',
         why_not_yet='絵はまだ届いていない。census は判定を読まず、届いた絵を LS へ写すだけ'),
    dict(path="data/census_full/r2c_stage_images/r2c_stage_images_check_20261129.csv",
         what="Track R の便R2c の画(20層 × 3枚、ユーザー承認の発注)。sha 62 OK・点検の表の鍵は発注の一覧と一致。描けなかった 0・空 0・白一色 0・枠の位置 20行とも合う・恒久除外 0。注意の層(抽出側の数): 頁全体を1色で塗った層 1・ごく薄い 6・明るい灰が主か灰だけ 2・頁でほとんど見えない 5。census は画を開かずに R の data へ写した",
         why_not_yet="使うのは R(作者に渡す承認は R が取る)。census の表には入れない"),
    dict(path="inbox/deliver_r2c_stage_images_20261129.md", what="抽出側の納品の本文(便R2c の画)", why_not_yet="上の行と同じ"),
    dict(path="inbox/note_census_r2c_images_approved_20261129.md", what="Track R の連絡: 便R2c の画の発注にユーザーの承認(census でもユーザーに問うて発注した)", why_not_yet="画は届いて R へ写した(上の行)"),
    dict(path="data/census_full/r2c_stage_hearing_key_20261129.csv",
         what="Track R の R2 の便R2c 20層(種 2、便R2b と同じ手順)。母集団 46,962 → raster の門 44,517 → 既に引いた層を外す 44,477(便R2a 後 20・便R2b 後 20、他 0)。清書 8 / 下絵 6 / なし 6、作品フォルダー 18、非表示 6。重なり 0・raster でない 0・フォルダー 0。v3 と同じ列の行も作った(v3 に在る 8 層は全列一致)。Track R の data へ写した",
         why_not_yet="聞き取りの表。画は未発注(ユーザーの承認を R が取る)"),
    dict(path="inbox/note_census_order_r2c_stage_sample_20261129.md", what="Track R の依頼: 便R2c 20層を引く", why_not_yet="引いて返した(上の行)"),
    dict(path="data/census_full/q34d/q34_06_grey_check_20261129.csv",
         what="Track Q の Q34 の白一色の層の画を灰の地(128)で1枚描き直した版(ユーザー承認の発注)。sha 2 OK・鍵は前の便と同じ・原寸の描いた画素の数も前の便と同じ。census は画を開かずに Q の data へ写した",
         why_not_yet="使うのは Q(作者に渡す承認は Q が取る)。census の表には入れない"),
    dict(path="inbox/deliver_q34_06_grey_20261129.md", what="抽出側の納品の本文(上の行)", why_not_yet="上の行と同じ"),
    dict(path="data/census_full/guess/kakimoji_guess_n_check_v2_20261129.csv",
         what="描き文字の推測の列の N の側の突き合わせ v2: Q30 の作者の20行(Track Q が写した、sha 一致)を足した。前後: 母数 127 → 147 層 / N が 1 で作者が描き文字 17/18 → 22/23 / 作者が描き文字の層の取りこぼし 30/47 → 38/60(名前 effect 27 → 35)/ 名前 effect を除くと 17・取りこぼし 3(20)→ 22・取りこぼし 3(25)。v1 は消さない。Track L の data へ写した",
         why_not_yet="狙って引いた群なので率を母集団の率として引用しない。使うのは L"),
    dict(path="data/census_full/q30/q30_author_answers_20261125.csv",
         what="Q30 の作者の20行の表(Track Q が写した、sha 先頭 31a24f78)。札 描き文字 13 / 効果線 5 / その他 1 / 線画 1(併合の前の聞き取り)",
         why_not_yet="上の突き合わせに使った。群に寄せた20行で割合ではない"),
    dict(path="inbox/note_q_census_q30_answers_and_q34_06_white_layer_20261129.md",
         what="Track Q: Q30 の作者の表を写す / Q34 の白一色の層の画を灰の地で1枚描き直す頼み(ユーザー承認の上で抽出側へ発注した)",
         why_not_yet="描き直しの画は未着"),
    dict(path="data/census_full/r2b_stage_images/r2b_stage_images_check_20261129.csv",
         what="Track R の便R2b の画(20層 × 3枚、ユーザー承認の発注)。sha 62 OK・点検の表の鍵は発注の一覧と一致。描けなかった 0・空 0・白一色 0・枠の位置 20行とも合う・恒久除外 0。注意の層(抽出側の数): 白い塗りが大半 1・ごく薄い 4・明るい灰が主か灰だけ 2・頁でほとんど見えない 4。census は画を開かずに R の data へ写した",
         why_not_yet="使うのは R(作者に渡す承認は R が取る)。census の表には入れない"),
    dict(path="data/census_full/q34d/q34_draw20_images_check_20261129.csv",
         what="Track Q の Q34 の作者の20行の画(頁 20 + 層 20、ユーザー承認の発注)。sha 41 OK・対応表の鍵は発注の一覧と一致。描けなかった 0・非表示 0・恒久除外 0。層の画に層の不透明度を当てたが20層とも不透明なので変わらない。白一色の層 1(白地の画では見えない)。census は画を開かずに Q の data へ写した",
         why_not_yet="使うのは Q(作者に渡す承認は Q が取る)。census の表には入れない"),
    dict(path="inbox/deliver_r2b_stage_images_20261129.md", what="抽出側の納品の本文(便R2b の画)", why_not_yet="上の行と同じ"),
    dict(path="inbox/deliver_q34_draw20_images_20261129.md", what="抽出側の納品の本文(Q34 の画)", why_not_yet="上の行と同じ"),
    dict(path="data/census_full/cs_v3/cpg_a_verdict_v3_20261129.csv",
         what="Track LS の ComicStudio の層の除外の札の表 v3(ユーザーの決定 11-29「入れて」: 形の無いトーン層を空の脚に)。216,622行、sha 一致。v3 の札 90,145(v2 の 23,177 + 形の無いトーン層 66,968)。v1・v2 の列は v2 の表と全行同じ。census が形の表から組み直して違う行 0",
         why_not_yet="ComicStudio から層を引く発注の門に使う(ユーザーの決定)。作者の分類ではない。公開の表には入れない"),
    dict(path="inbox/note_census_ls_cpg_a_v3_gate_20261129.md",
         what="Track LS の知らせ: ComicStudio の除外の札を v3 に替え、発注の門を v3 の列にしてほしい",
         why_not_yet="突き合わせて門を替えた(上の行)"),
    dict(path="data/census_full/cs_ctn/cs_ctn_shape_columns_PRIVATE_20261129.csv",
         what="ComicStudio のトーン層(v3 の層の表の .ctn の行)100,392層に形の列(抽出側の納品、ユーザー承認の発注)。sha 一致・鍵は層の表と重なり 0・漏れ 0。読めた 33,589 / 空(タイルが無い)66,800 / 読めない 3。読めた層は 1bit 31,165・8bit 2,424、形が 0 画素 168、画布の外にしか形が無い 521。どの層も空の頁 248 / 4,625。census が表の中で数え直して全部一致。Track LS の data へ写した",
         why_not_yet="使うのは LS(空を札にするかは LS が登録する)。census の公開の表には入れない"),
    dict(path="inbox/deliver_cs_ctn_shape_columns_20261129.md",
         what="抽出側の納品の本文(上の行の表)",
         why_not_yet="上の行と同じ"),
    dict(path="data/census_full/guess/kakimoji_guess_n_check_20261129.csv",
         what="描き文字の推測の列の N の側(名前の規則)を、census が持つ作者の答えの上で数えた(Track L の頼み。規律13)。描き文字の42層・Q29 の20行・Q31〜Q33 の作者の札 68行を畳んで 127層(畳んだ 3)。N が 1 の 18層のうち作者が描き文字 17 / 作者が描き文字の 47層のうち N が 1 17・取りこぼし 30(名前 effect 27・下絵で始まる 1・ちょうど線画 1・その他 1)。名前 effect を除くと 20層のうち 17・取りこぼし 3。推測の列と合わせて Track L の data へ写した",
         why_not_yet="狙って引いた群なので率を母集団の率として引用しない。Q31〜Q33 の札は動きの線を併せた分類。Q30 の作者の20行は census に表として無く入っていない(Q が写せば数え直す)"),
    dict(path="inbox/note_l_census_kakimoji_guess_column_for_l_20261129.md",
         what="Track L の頼み: 描き文字の推測の列の N の側を L にも配り、作者の答えの上の的中と取りこぼしを添えてほしい(ユーザーの裁定: 名前 effect の単位は L の範囲の外、名前に描き文字の単位は名前で外す)",
         why_not_yet="写しと数を返した(上の行)。使うのは L"),
    dict(path='data/census_full/cs_v3/cpg_a_verdict_v2_20261129.csv',
         what='ComicStudio の層の a v2 の判定の表(Track LS から。216,622行、sha 一致)。census が層の表から同じ規則で組み直した札と行ごとに一致(違う 0)。札 23,177 = タイル無し 20,623 + 描いた画素0 68 + 型紙のしみ 2,486',
         why_not_yet='.cpg から層を引く発注の門に使う(いま発注は無い)。組み直しの一致は同じ材料からで、作者の分け方の点検ではない'),
    dict(path='inbox/note_census_ls_cpg_a_v2_exclude_in_orders_20261129.md',
         what='Track LS の通達: ComicStudio の層の a v2(空 + 型紙のしみ、23,177 / 216,622 = 0.10699)。ユーザーの決定で、抽出の発注でも除外する',
         why_not_yet='census は .cpg から層を引く発注で a v2 の札の層を門で外す(理由別に印字)。判定の表は LS に写しを頼んだ(未着)。いま .cpg から引く発注は無い'),
    dict(path='data/census_full/cs_mask/cs_ctn_vs_csp_hkr_PRIVATE_20261129.csv',
         what='ComicStudio のトーン層の形の調べ(抽出側): .cra と同じタイルの形式で読める。答え合わせの1作品(版5)の954層で CSP のマスクと違う層 0(画素まで一致 217・両方空 737)。版4 は CS の縮小画と置き場が合う(測れた99頁のうち94頁)。Track LS へ写した',
         why_not_yet='調べの報告で、層の表に形の列はまだ無い(足すのは発注。ユーザーの承認が要る)'),
    dict(path='data/census_full/cs_v3/cs_8bit_layers_thumb_check_PRIVATE_20261129.csv',
         what='ComicStudio の 8bit の層の調べ(抽出側): 同じ名前の 8bit の層 2,486(1頁に1層)は同じ型の薄いしみで、CS 自身の縮小画にも CSP の変換にも出ない。しみ以外の 8bit 170層は CS が描いている(縮小画で測れる36層のうち)。Track LS へ回した',
         why_not_yet='使うのは LS(a の脚に入れるか)。census の層名の棚卸しで同じ名前は 2,642層で、しみの印で見分けたのは抽出の 2,486層'),
    dict(path='data/census_full/r2b_stage_hearing_table_v2_20261129.csv',
         what='便R2b の引き直し(Track R の登録 追補6): raster でない層を外す門を足し(46,942 → 44,497)、filter の1行を同じ層の raster から種 1 の続きで引き直した。v3 と同じ列の行も _v2 で',
         why_not_yet='聞き取りの表。画は未発注(ユーザーの承認を R が取る)。前の表は消さない'),
    dict(path='data/census_full/r2b_stage_hearing_table_20261129.csv',
         what='R2 の便R2b の20層(Track R の頼み、登録の追補4・5): 追補3 の母集団 46,962 から既に引いた層を外して 46,942、清書 8 / 下絵 6 / なし 6、種 1。役割の表 v3 と同じ列の行も同じ器具で作った(v3 に在る9層は全列一致)',
         why_not_yet='聞き取りの表。画は未発注(ユーザーの承認を R が取る)。20層のうち1層は種別が filter(門は folder だけ)'),
    dict(path='data/census_full/r4_film_nashi_role_v3_rows_20261129.csv',
         what='R4 の30層に、役割の表 v3 と同じ列の行(Track R の頼み。名前を付けた記録のためで判定には使わない)。30層とも v3 の外で、画素の列は全頁の画素の表から',
         why_not_yet='使うのは R。描画色の4列は30層で空(測っていない)'),
    dict(path='data/census_full/r2a_stage_role_v3_rows_20261129.csv',
         what='便R2a の20層に、層の役割の表 v3 と同じ列の行(Track R の頼み)。v3 に在る11層は全列が v3 と一致、引き直した9層の画素の列は全頁の画素の表から(2つの表は11層で13列とも一致)',
         why_not_yet='使うのは R。描画色の4列は9層で空(測っていない)。後の便でも同じ器具で出す'),
    dict(path='doc/db_snapshot.md',
         what='構造 DB の断面を替えた(ユーザー 2026-11-29「新しくする」): 10-26 17:57 → 11-29 10:09(sha 9879b9e5…、供給元の値と一致)。前の断面は作業木の外に残した。census が全部の表を行で比べた違い: 頁の画布の画素の値 1,150行(.lip)/ 層の色の列 1,000行(11-02 の1ビットの直し)/ フォルダーの描いた層の数 1,276行(その派生)/ コマ枠の列が6本と表が3つ増えた。他は行まで同じ',
         why_not_yet='公開の表は作り直して器具の版の1行のほかは変わらない。非公開の表は作り直していない(過去の結果は撤回しない): 効くのはテンプレートの候補の表2本(画布)と、マスクの枚数の表(色の列。14頁のうち2頁が直しの頁)。ほかの器具は色の列を便の CSV から読む'),
    dict(path='inbox/note_census_structure_db_rebuilt_canvas_cm_20261129.md',
         what='抽出側が構造 DB を組み直した(ユーザーの決定): 前の DB との違いは .lip 1,150頁の画布の画素の値だけ(直した値)。Track LS の返事: LS の器具と a の脚は .lip の画布を読まない(効かない)',
         why_not_yet='census の器具は 10-26 の断面に sha で固定したまま。新しい断面に替えるかは決めていない(替えれば効くのはテンプレートの候補の表 2本だけ、上位20は同じ)'),
    dict(path='data/census_full/canvas_unit/lip_canvas_unit_cm_pages_20261129.csv',
         what='抽出側の訂正: CSP の画布の単位 1 は cm(前の読みは inch)。構造 DB の .lip 1,150頁の画布の画素の値が 2.54倍。ComicStudio の第1段の表には効かない。直した値の表(1,150行、sha 一致)',
         why_not_yet='構造 DB は組み直していない。census で効くのはテンプレートの候補の表 2本(467行・8行の画布の値)。直した値で数え直すと署名の数が変わる名前は 4、聞き取りに出した上位20の組と並びは同じ。役割の表 v3 には該当頁 0行'),
    dict(path='data/census_full/cs_mask/cpg_mask_presence_hkr_pages_20261129.csv',
         what='ComicStudio の層のマスクの答え(抽出側、Track LS の頼み): 答え合わせの1作品(版5、56頁)を CSP で変換したもので、マスクを持つ層 954 は全部トーン層。.cra でマスクを持つ層 0、.cra が空か画素0でマスクを持つ層 0。Track LS へ写した',
         why_not_yet='使うのは LS。1作品・版5 だけの数で版4 へ広げない。変換でマスクが落ちた可能性は確かめられない。トーン層の形の解読は発注していない'),
    dict(path='data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_v2_20261129.csv',
         what='ComicStudio v3 の層の表 _v2(写し。宛先は Track LS): 画布 600dpi の頁で .cra のずれの単位を直し、画布に置いた後の画素の列だけを直した。216,622行・列は前と同じ。census で突き合わせて、違うのはその列の 3,081層だけ(他の列は全行同じ)。縮小画との答え合わせ 4,808頁も同封',
         why_not_yet='使うのは LS。census の層名の棚卸しは層の上の画素の列を使い、置いた後の列を使わないので数は変わらない(作り直さない)。前の表は消さない'),
    dict(path='data/census_full/r2a2_images/r2a2_stage_images_check_20261128.csv',
         what='便R2a の引き直し9層の画 27枚(sha 29本一致)と抽出の点検の表2本。Track R へ写し、行 → 画の対応の表(20行そろった)を置いた',
         why_not_yet='聞き取りの画。答えは R が受けて返す。空・描けない・白一色 0。頁全体を1色で塗った層 1・ごく薄い層 2'),
    dict(path='outbox/push_census_order_cpg_mask_presence_hkr_20261129.md',
         what='Track LS の頼みを抽出側へ回した発注: ComicStudio の層の形式に層ごとのマスクが在るか、答え合わせの1作品(版5、CSP で変換したもの)でマスクを持つ層の数とそのうち .cra が空か描いた画素0の層の数。ユーザーの承認 2026-11-29',
         why_not_yet='発注した。答え待ち。数だけで画は作らない。答えは版5の話で版4 へ広げない'),
    dict(path='data/census_full/q31/q_effect_author_labels_20261128.csv',
         what='名前 effect の層の作者の札に併合の列 author_class_v2 を足した(ユーザーの決定 2026-11-28: 描き文字と動きの線は分けず「描き文字・動きの線」の1つ)。83行は変わらない。札の語の列は書き換えていない',
         why_not_yet='前 描き文字 17・動きの線 1 → 後 描き文字・動きの線 18。他の分類は同じ(黒消し 52 / 効果線 10 / その他 2 / どれでもない 1)。狙って引いた群の札で割合ではない'),
    dict(path='outbox/r2a2_stage_images_order_20261128.csv',
         what='便R2a の引き直し9層の画の発注(3枚ずつ、便R2a と同じ描き方)。ユーザーの承認 2026-11-28',
         why_not_yet='発注した。納品待ち。届いたら sha を確かめて Track R に写す'),
    dict(path='data/census_full/r2a_stage_hearing_table_v2_20261128.csv',
         what='便R2a の引き直し(Track R の登録 追補3): フォルダーの層を外す門を足し、フォルダーだった9層を同じ層の中で種 0 で引き直した20行',
         why_not_yet='聞き取りの表。母集団 85,867 → 46,962(folder 印が真 38,905 を外した)。残す 11 / 引き直し 9。新しい9層の画は未発注(ユーザーの承認待ち)。R4 の30層と 膜 6,560層の folder 印が真は 0'),
    dict(path='data/census_full/r2a_images/r2a_stage_images_check_20261128.csv',
         what='R2a の聞き取りの画 20層 × 3枚(60枚、sha 62本一致)と抽出の点検の表2本。Track R へ写した',
         why_not_yet='聞き取りの画。答えは R が受けて返す。問う層 20 のうち構造 DB の folder 印が真の層 9(抽出が空・描けないとした 5 を含む)。母集団 85,867 層のうち folder 印が真 38,905。外すかは R の登録が決める'),
    dict(path='data/census_full/q31/q_effect_author_labels_20261128.csv',
         what='名前 effect の層の作者の札の列(Q31〜Q33、Track Q の頼み、ユーザー 11-28): 作者の答え 68 + 写しの組の最も早い頁から写した 15 = 83行。写した行は label_source で書き分けた。写さなかった 0',
         why_not_yet='作者の札で推測の列ではない。狙って引いた群なので割合として引用しない。当て方の当たる層は5つの作品フォルダーの中だけ。Track Q の data/census へ写した'),
    dict(path='inbox/reply_census_l_q33_kc_ruling_labels_20261128.md',
         what='Track Q: Q33 が閉じた。名前 effect で当て方の当たる層 28 の作者の札(黒消し 27 / その他 1、作品フォルダー 4)。札の表は Q の木の data。写しの組の遅い方 15層は聞いておらず、最も早い頁の札に従うのが Q の扱い',
         why_not_yet='作者の札で推測の列の頼みではない。census が列に載せるときは写しからの15層を書き分ける。当て方の 35/35 は群に寄せて引いた行なので割合として引用しない'),
    dict(path='inbox/note_census_r2a_images_approved_20261128.md',
         what='Track R: 便R2a の20層の画の発注にユーザーの承認(R の問いに「OK」)。census の問いにも「発注する」。20層 × 3枚、前の聞き取りと同じ描き方。抽出側へ発注済み',
         why_not_yet='画の便が未着'),
    dict(path='data/census_full/r2a_stage_hearing_table_20261128.csv',
         what='Track R の便R2a の試しの20層(名前の当て方で 清書 8 / 下絵 6 / なし 6、種 0)。母集団 312,762 から門(恒久除外・a v12・空・学習の作品と同じ単位)の後 85,867。除く鍵のうち前の聞き取りの30層の 28 は門の後に残り、母集団から除いた。2 は a v12 で外れる',
         why_not_yet='聞き取り用の表で列ではない。R の data/census へ写した。画の発注はユーザーの承認待ち'),
    dict(path='data/census_full/cs_v3/comicstudio_v3_layers_PRIVATE_20261128.csv',
         what='抽出側の ComicStudio の新しい読み方の全頁(2026-11-28、ユーザーの直接の指示、宛先 LS・写し census): 頁 4,852・層 216,622、層の木(重なり順・入れ子・表示)と .cra の画素の数。sha 3/3 一致。版 4 の 887頁の木の読みは答え合わせ無し',
         why_not_yet='母集団・構造 DB には入れない(第1段と同じく不明の残りがあり、入れるかはユーザーの判断)。層名の棚卸しを LS の依頼で作った'),
    dict(path='data/census_full/cs_v3/comicstudio_v3_vs_august_20261128.csv',
         what='抽出側: 8月の ComicStudio の抽出 3,126層と新しい読み方の比べ。格子が違っていた 25層、継ぎ目比 3 以上は 22層から 17層へ、名簿に無い層 13。sha 1/1 一致',
         why_not_yet='宛先は LS。8月の抽出を作り直すかはユーザーの承認が要る'),
    dict(path='data/census_full/cs_v3/cpg_v3_name_inventory_PRIVATE_20261128.csv',
         what='ComicStudio v3 の層名の棚卸し(Track LS の依頼、非公開): 行 = 拡張子 × 層名 1,329、恒久除外 0、テキストの層は1行に畳んだ。作品単位は構造 DB から引けない作品フォルダー 96 をフォルダー名で数えたので上界',
         why_not_yet='LS の data/census へ写した。何を落とすかは LS と作者が決める'),
    dict(path='data/census_full/q33d/q33_kc_ruling_images_check_20261128.csv',
         what='Q33 の作者の裁定 28層の画(抽出側、2026-11-28): 頁の合成 28 + 層 28 = 56枚、描けなかった 0、恒久除外 0、非表示 0。sha 57/57・鍵 56/56 一致',
         why_not_yet='聞き取り用の画で列ではない。Track Q の data/census へ写した。作者へ渡す承認は Q が取る'),
    dict(path='inbox/reply_all_track_s_closed_20261128.md',
         what='基盤の通達(ユーザーの決定 11-28): Track S を閉じた。値は撤回しない。起こす宛先から S を外す。対 v6 の不具合の調べは census と抽出側の件として残る',
         why_not_yet='通達で列ではない。対 v6 の不具合を直す・作り直すはユーザーの承認待ちのまま'),
    dict(path="inbox/reply_census_comicstudio_cs_v3_status_20261128.md",
         what="抽出側: ComicStudio の新しい読み方の全頁 4,852 はユーザーの直接の指示(11-27)。表は今日 Track LS へ納品(写し census)。11-20 の5頁の答え合わせは、ユーザーの CSP 変換 56頁(版 5)の突き合わせで置き換わった。版 4 の 887頁の木の読みは未確認(親の無い深さ 7頁・30層)。8bit の灰の層 54 は未解決。画は作っていない",
         why_not_yet="便が未着。11-20 の第1段の表(重なり順ほか不明)は撤回しないが、新しい表が来たら前後の数を両方印字して扱いを決める。第1段の表への単位の読み違いの影響は未洗い出し"),
    dict(path="inbox/note_q_census_q33_kc_ruling_images_order_20261128.md",
         what="Track Q の Q33(名前 effect の28層を作者の裁定へ。新しい画素の列は無い)の画の発注依頼。56行 = 頁 28 + 層 28、作品フォルダー 4、恒久除外の名簿との当たり 0、BOM 無し、sha 一致。ユーザー承認の上で抽出側へ発注済み",
         why_not_yet="画の便が未着"),
    dict(path='data/census_full/q32d/q32_draw20_images_check_20261128.csv',
         what='Q32 の作者の20行の画(抽出側、2026-11-28): 頁の合成 20 + 層 20 = 40枚、描けなかった 0、恒久除外 0、非表示 0。sha 41/41・鍵 40/40 一致。1頁は合成の器具のメモリの直し(抽出側 53aab69、画は不変と報告)の後に描いた',
         why_not_yet='聞き取り用の画で列ではない。Track Q の data/census へ写した。作者へ渡す承認は Q が取る'),
    dict(path='data/census_full/pair_v6_defect/pair_v6_defect_check_panels_20261127.csv',
         what='対 v6 の不具合の候補 3頁の調べ(抽出側、2026-11-27): コマごとの線画・下絵の墨と重心のずれ 13行、層ごとの表 331行(非公開)。sha 2/2 一致、対は作り直していない',
         why_not_yet='事実の確かめで列ではない。直す・作り直す・画を出すはユーザーの承認待ち。Track S の data/census へ写した'),
    dict(path="inbox/reply_all_track_e_closes_layer_sort_opens_20261127.md",
         what="基盤の通達(ユーザーの決定 11-27): Track E を閉じ、決定論の層の仕分け a と版の鎖・聞き取りの画面の部品・ComicStudio の結果は新しい track LS へ。E の木には線画らしさの審判だけが残る。a は v12 のまま LS が引き継ぐ",
         why_not_yet="census の宛先を変えた(a の話は LS へ)"),
    dict(path="outbox/push_census_order_pair_v6_defect_check_20261127.md",
         what="ユーザー承認(11-27「承認」)で、対 v6 の不具合の候補 3頁を抽出側に調べてもらう発注(選んだ層・選ばなかった線画らしい層・ずれの大きさ・QC が拾えない訳)。対は作り直さず、器具も直さない",
         why_not_yet="調べの便が未着"),
    dict(path="inbox/note_census_s_pair_defect_from_hb2_20261127.md",
         what="Track S の通知(前の2頁の続き): 作者の聞き取りで対 v6 の不具合の候補 1頁(線画に効果線しか写っていない)。QC は ok。抽出側と Track D に通知として回した(候補は計 3頁、直しは頼んでいない)",
         why_not_yet="対の品質の列にはしない。次に対の抽出を直すときの材料"),
    dict(path="inbox/note_q_census_q32_draw20_images_order_20261128.md",
         what="Track Q の Q32(曲線の無さを黒消しの判定に入れる。ユーザーの問いから、新しい画素の列は無い)の作者の20行の画の発注依頼。40行・20層とも Q31 の一覧の中で黒消しの列を測れた層・恒久除外 0・写しの遅い方 0・答えや裁定の在る層 0・sha 一致。ユーザー承認の上で抽出側へ発注済み",
         why_not_yet="画の便が未着"),
    dict(path="data/census_full/q31d/q31_draw20_images_check_20261127.csv",
         what="Q31 の作者の20行の画の便(頁の合成 20 + 層 20、描けなかった 0、恒久除外 0、非表示の層 0)。sha 41 OK・発注の一覧と鍵が一致。頁の合成でトーンを平らに 317・グラデーションを塗らない 91・描画できなかった層 11(6頁)。Track Q の data へ写した",
         why_not_yet="使うのは Track Q(作者に渡す承認は Q が取る)。census の表には入れない"),
    dict(path="inbox/note_q_census_q31_draw20_images_order_20261127.md",
         what="Track Q の Q31 の作者の20行の画の発注依頼。40行・20層とも Q31 の一覧の中で黒消しの列を測れた層・恒久除外 0・写しの遅い方 0・答えや裁定の在る層 0・sha 一致。表の列名と先頭の印を census がそろえて送った。ユーザー承認の上で抽出側へ発注済み",
         why_not_yet="画の便が未着"),
    dict(path="data/census_full/q31/q31_author_rulings_v2_20261127.csv",
         what="作者の裁定の表 v2(作者の訂正 11-27「よくみたら１６あった、訂正」): 打ち切りの頁の1つの黒消しは 16本で構造 DB の層の数と一致、前の版の 14本と差 2 は取り消し。前の版は書き換えない。Track Q の data へ写した",
         why_not_yet="分類の登録は Track Q"),
    dict(path="data/census_full/q31/q31_effect_bar_layers_20261127.csv",
         what="Q31 の列の便(名前 effect の 2,294層): 黒消しの列 描いた 2,278・打ち切り 16層(4頁)、灰の統計 2,294 全部、合成の既知セル合格。鍵と順が発注と一致、sha 7 OK。器具の版は打ち切りと速くした直しを足したもの(値は同じと抽出側が確かめた)。Track Q の data へ写した",
         why_not_yet="使うのは Track Q"),
    dict(path="data/census_full/q31/q31_author_rulings_20261127.csv",
         what="作者の裁定(11-27、抽出側経由): 計算が終わらなかった4頁の effect 16層 —— 2頁の 12層は効果線でも黒消しでもなく動きを表す線(黒消しは修正用のフォルダーの中に形の名前で1本1層)、2頁の 4層は墨を散らせたような効果。ユーザーの言葉: effect の層を黒消し・描き文字・効果線・動きの線・その他に分けたい、Track Q の仕事",
         why_not_yet="分類の登録は Track Q。census は答えを記録しただけ"),
    dict(path="inbox/note_census_s_pair_defects_from_h4_20261128.md",
         what="Track S の通知(ユーザーの指示: ペア抽出はまだ改善の余地があるはず、知らせる): 作者の聞き取りで対 v6 の不具合の候補 2頁(線画が黒いかたまり / 下絵と線画が半コマほどずれる)。2頁とも QC は ok・aligned。抽出側と Track D に通知として回した(直しは頼んでいない)",
         why_not_yet="対の品質の列にはしない(2件、QC の列で拾えるか不明)。次に対の抽出を直すときの材料"),
    dict(path="inbox/reply_census_q_bar_segment_count_decisions_20261127.md",
         what="Track Q 経由のユーザーの決定(11-27): 本数の外れ値は今は規則にせず Q31 の腕として登録、重い成分は飛ばさず Q31 は全部出す、主は輪郭の列で骨格の計算は省かない。抽出側に回した(Q31 の発注は変わらない)",
         why_not_yet="Q31 の列の便が未着"),
    dict(path="data/census_full/q31/bar_segment_count_distribution_layers_20261127.csv",
         what="抽出側の相談の表: 細線化の本数の度数分布(名前で引いた黒消しの材料 651層と Q31 の途中 2,115層)。ユーザーの考え(本数の外れ値なら黒消しでない)を規則にするかの相談。sha OK。規則は Track Q とユーザーが決めるので Q に回し、Q31 は発注どおり全部出すよう抽出側に返した",
         why_not_yet="規則の決定は Q。名前の黒消しは作者の分類ではない(的中率を隣に置く必要)"),
    dict(path="inbox/reply_census_e_cloud_copy_groups_correction_20261126.md",
         what="Track E の訂正: 雲の3層を1つの絵と書いたのは言い過ぎ。2層は同じファイル、3層目は別のファイルで同じ絵かは分からない。版の聞き取りにまとめる案に同意",
         why_not_yet="版の聞き取りはユーザーの承認を取ってから"),
    dict(path="inbox/note_census_e_mono5_rerun_read_and_the_frame_is_138_names_20261126.md",
         what="Track E の確認: 5層の流し直しを独自に数えて全部白(予告どおり)。白さの棚卸しの枠は 4,878 / 135名前 → 4,883 / 138名前、表の作り直しは頼まない。census が写しの組で答えた: 雲の3頁のうち2つは同じファイル(写し)、1つは別のファイルで版かは分からない(作者に問う領分)",
         why_not_yet="版の聞き取りはユーザーの承認を取ってからまとめて"),
    dict(path="data/census_full/white_column/white_column_mono5_v2_20261126.csv",
         what="白だけのモノクロの5層の白さの列 v2(抽出側が器具を直して流し直した、ユーザーの決定)。5層とも描いた画素の全部が白(前の版は全部純黒と数えていた)。既知セル 13層は前の版と全部同じ、描いた画素の数も同じ。作者の見た目の言明と合う。調査中を解いた",
         why_not_yet="前の版の白さの表は書き換えない。この5層は v2 の値で読む"),
    dict(path="inbox/note_census_e_sorting_is_final_five_layers_20261126.md",
         what="Track E の通達: 1,893層の結果を受けて、白さの列に拠る E の結果5件の仕分けを確定(4件無傷、白さの棚卸しの取りこぼし 5層以下・3名前以下)。5層の流し直しで棚卸しに現れる名前を先に書いた。a v12 は動かない",
         why_not_yet="頼みは無い。5層の流し直しの便を待つ"),
    dict(path="data/census_full/mono_white_check/mono_both_block_forms_20261126.csv",
         what="黒も白も使うモノクロの層で白さの列が全部純黒の 1,893層のブロックの形の便: 色の面の無いブロックを持つ層 0、全部純黒は画素どおり。白さの列の取り違えは白だけの5層だけと確定。sha OK・鍵が発注と一致。ユーザーの決定で5層だけ器具を直して白さの列を別の版で流し直す発注を出した",
         why_not_yet="調査中は白だけの5層 × 色の列だけ。流し直しの便が未着"),
    dict(path="inbox/note_census_e_mono_white_closed_for_a_and_the_bounded_residual_20261126.md",
         what="Track E の通達: モノクロの白さの誤りから a に届く道は数えて閉じた(空の条項のモノクロ 1.4% 対 母集団 8.0%、a v12 は動かない)。白さの列に拠る E の結果5件を読み直した: 4件は無傷、白さの棚卸しに取りこぼし 5層以下・3名前以下。残る4層の持ち分は Track Q と Track R",
         why_not_yet="頼みは無い。1,893層の便が返ったら E がもう一度表を出す"),
    dict(path="inbox/reply_census_q_mono_scope_narrowed_ack_20261126.md",
         what="Track Q の頼み: Q2 の 825層のモノクロ 58層の黒白の印と、調査中の 1,893層に入る数。census が数えた: 入る 47(黒消しの材料の 46 全部と髪や服のベタの対照 1)、黒だけ 2 は戻る、白を持つ 9 は入らない。Q1 の層は Q2 と同じ 825層の一覧",
         why_not_yet="1,893層のブロックの形の便が未着"),
    dict(path="data/census_full/mono_white_check/mono_white_check_layers_20261126.csv",
         what="モノクロの層の白さの確かめの便(14層): 原因は器具が白だけのモノクロの層(黒の印 0・白の印 1、色の面の無い 1bit)を黒に描いていたこと。構造 DB 全体で当たる層は5層(census が raw から数え直して同じ)、5層とも白さの列の発注に入り、ほかの一覧には入らない。α は正しい。空の条項の表現色にモノクロの偏りは無い(母集団 8.0%、空の条項 1.4%)。黒も白も使う層で全部純黒の 1,893層の保存形式を数える続きを、ユーザー承認の上で発注した",
         why_not_yet="調査中を 5層 + 1,893層 × 色の列に狭めた。白さの列の流し直しは続きの便が返ってからユーザーに聞く"),
    dict(path="inbox/note_census_e_white_cannot_reach_a_fifth_of_the_base_masks_20261126.md",
         what="Track E の通達: 取り下げた所見の代わりに測った形 —— 白さ 0.99 以上は描いたベースマスクの 93.9% を回収するが、母集団の 20.2%(画素の無い形式と描いていない層)では白さが定義されない。名前 base の率は分母を併記する",
         why_not_yet="頼みは無い"),
    dict(path="inbox/note_census_eqr_e_withdraws_finding1_and_names_what_rides_on_the_white_column_20261126.md",
         what="Track E の通達: ベースマスクは色では引けないという所見を取り下げ(拠った白さの値が壊れていた)、白さの列に拠る E の結果5件に名前を付けた(撤回しない)。a は白さの列を使っていないので v12 は動かない。census が数えて返した: ベースマスクの名前 5,312層のうち表現色モノクロは1層だけ、名前 base の白さの率 0.276 はモノクロでは動かず分母(.lip 155・描いていない 558)で動く",
         why_not_yet="5件の読み直しは E が、モノクロの確かめの便が返ってから"),
    dict(path="data/census_full/q31_colour_type_20261126.csv",
         what="Track Q の頼み: Q31 の 2,294層の表現色(構造 DB の既存の列を鍵に付けただけ)。全部グレーで、モノクロの層の白さの疑いに当たらない。Q2 の 825層にモノクロ 58(黒消しの材料B 46 は灰の統計で全部純黒・髪や服のベタ 12)、Q3 の 107層にモノクロ 0。Track R の曝露は 2層(R の返事)。ほかの2器具が同じ読み方かを抽出側への確かめに追記した",
         why_not_yet="確かめの便が未着。Track Q の data へ写した"),
    dict(path="inbox/reply_census_r_mono_white_r_exposure_20261126.md",
         what="Track R の返事: R は白さの列を使っていない。別の器具の純黒の列を R3 の 426層で使い、モノクロの層は 2(R3 は棒に届かず主張なし、撤回するもの無し)",
         why_not_yet="確かめの結果がその器具に当たるかを抽出側に聞いた"),
    dict(path="outbox/mono_white_check_order_20261126.csv",
         what="作者の言明 11-26(番号の無い下地の名前の層は見た目も白い、純黒ではない)で、白さの列がモノクロの表現色の層の白を黒と数えている疑い(描いた画素の在るモノクロの層 7,948 のうち 4,897 が全部純黒)。ユーザー承認の上で抽出側へ確かめを発注(14層: 当の層・全部純黒 9・白を持つ 3・グレーの対照 1)。訂正: census はその層を全部純黒と書いた(器具の数を見た目として書いた)",
         why_not_yet="確かめの便が未着。それまでモノクロの層 × 白さの列は調査中(E・R・Q に通達)"),
    dict(path="data/census_full/a_verdict_v12_20261126.csv",
         what="a の判定 v12(作者の裁定 11-26: 番号の無い下地の名前の1層もベースマスク)。tools/census/a_verdict_v12.py。v11 219,801 → v12 219,802 / 437,425(6桁 0.502488 → 0.502491)、曝露 7,252 / 22,849 は動かない。Track E の数と一致。所見: ベースマスクは画素の色では引けない(その層は全部純黒)/ 下地の名前は 3D の印ではない",
         why_not_yet="札であって合成の削除ではない"),
    dict(path="data/census_full/is_base_mask_v4_20261126.csv",
         what="ベースマスクの列 v4(作者の裁定 11-26、ファイルを開いて: 番号の無い下地の名前の1層は植物のベースマスクで扱いは下地N と同じ。ただし 3D ではなくパターンブラシで描いたもののようにみえる)。v3 5,311 → v4 5,312",
         why_not_yet="a v12 は Track E が立てる。下地の系統の名前は 3D の印にならない(R・Q に伝えた)"),
    dict(path="inbox/note_census_e_v11_confirmed_and_shitaji_white_premise_20261126.md",
         what="Track E の確認: a v11 を独自に数えて一致(219,801 / 437,425、曝露 7,252 / 22,849、理由別の和も一致)。番号の無い下地の名前の1層の前提の訂正を受け取り、E も白さを引き直さなかったと名乗った",
         why_not_yet="頼みは無い。その1層はユーザーがファイルを開いて見る"),
    dict(path="data/census_full/a_verdict_v11_20261126.csv",
         what="a の判定 v11(作者の答え 11-26: 下地のコピーの名前の2層も同じ扱い)。tools/census/a_verdict_v11.py。v10 219,799 → v11 219,801 / 437,425(0.50248 → 0.50249)、曝露 7,250 / 22,845 → 7,252 / 22,849、Track E の数と両方一致。訂正: census は古い形式の下地3層を別々の頁と書いたが同じ1頁。作者への問いで番号の無い下地の名前の層を白い層と書いたが、描いた画素は全部純黒(白 0)",
         why_not_yet="札であって合成の削除ではない。番号の無い下地の名前の1層はユーザーがファイルを開いて見る"),
    dict(path="data/census_full/s2/s2_panel_shapes_pages_20261126.csv",
         what="S2 のコマの形の便(S の492頁、コマ枠のフォルダーから): 出した 437頁・コマ 2,211 / フォルダーが無い 46・修正用の名前のフォルダーだけ 9。sha 439 OK・頁の鍵が発注と一致。既知セル(前の便でコマの形を使った 306頁のコマの数)全部一致。154頁で重なり、15頁は頁の8割以上の形を持つ。Track S の data へ写した",
         why_not_yet="使うのは Track S。census の表には入れない(要る track が出たら列にする)"),
    dict(path="data/census_full/a_verdict_v10_20261126.csv",
         what="a の判定 v10(作者の裁定 11-26: 下地の番号の層は 3D 素材の LT 変換が作るベースマスク)。tools/census/a_verdict_v10.py。名前がちょうど下地の番号の 161層を落とす側へ: v9 219,638 → v10 219,799 / 437,425(0.50212 → 0.50248)、Track E の数と一致。曝露 7,249 / 22,844 → 7,250 / 22,845。同じ器具でベースマスクの列 v2(5,148 → 5,309)",
         why_not_yet="札であって合成の削除ではない。a v11 は E が立てる"),
    dict(path="data/census_full/is_base_mask_v3_20261126.csv",
         what="ベースマスクの列 v3(作者の答え 11-26、census の問い: コピーの名前の2層も同じ扱いでよい)。v2 5,309 → v3 5,311。番号の無い名前の1層は作者「わからない　一応直接見ておく」で入れていない",
         why_not_yet="a v11 は E が立てる。残る1層は作者の答え待ち"),
    dict(path="inbox/note_census_e_a_v10_shitaji_applied_two_corrections_20261126.md",
         what="Track E の通達: a v10 を立てた(219,799 / 437,425 = 0.50248)、訂正2件(161層は全部 .clip ではない・合成の害は 0 ではなく1層)、残る3つの名前を作者に聞いてほしい",
         why_not_yet="census で v10 を作って一致、作者に聞いた(上の2行)"),
    dict(path="data/census_full/shitaji_rinkaku_layers_20261126.csv",
         what="作者の裁定 11-26(下地の番号の層は 3D 素材の LT 変換が作るベースマスク)を受けた名前の総なめ(Track E の頼み、tools/census/e_shitaji_name_sweep.py、構造 DB の引き直し)。下地 164層(E の白さの棚卸しの 161 + 3: コピーの名前2・番号の無い名前1)、フォルダー 0。2014 の .lip の3層はクリッピングの土台で乗る層が計 5。輪郭線 292層(同じ親に下地を持つ 268)は a を動かさない数で R・Q へ。Track E の data へ写した",
         why_not_yet="ベースマスクの列の v2 は名前の集合を E が決めてから(v1 と版を分け、前後を印字する)"),
    dict(path="inbox/reply_census_s_s2_size_mismatch_was_s_error_20261126.md",
         what="Track S の返事: 対の画像の大きさの違い23頁は S の取り違え(同じ頁名の別の頁と比べた)で撤回、0頁が正しい",
         why_not_yet="census の側で直すものは無い。S2 のコマの形の便を待つ"),
    dict(path="inbox/note_census_s_s2_panel_shapes_20261126.md",
         what="Track S の S2 の依頼: S の492頁のコマの形をコマ枠のフォルダーから(区画の推し量りは入れない)。ユーザー承認の上で抽出側へ発注済み(頁ごとのコマ番号の画をキャンバスの画素で・コマの表・頁の表)。492頁・恒久除外 0・枠フォルダーが在る 437 / 無い 55。S の言う大きさの違い23頁は添付の表では 0頁で、S に出どころを聞き返した",
         why_not_yet="形の便が未着"),
    dict(path="data/census_full/e_shitaji_sample5_20261126.csv",
         what="Track E の頼み(ユーザーの指示 11-26: 下地の系統はファイルを直接開いて抜き取りで見る): 名前がちょうど下地の番号の層 161 から5枚(tools/census/e_shitaji_sample5.py、構造 DB の引き直し)。5層とも白 1.0000・乗る層 0・フォルダーの一番下で、すぐ上が輪郭線か線画。最も早い札は1層しかなく中位の決まりが効かなかった(弱みとして書いた)。Track E の data へ写した",
         why_not_yet="ユーザーが原稿のファイルを開いて正体を見る材料。作者の答えの後に E が a に当てるかを決める(当てる前の値段は E が印字済み)"),
    dict(path="inbox/note_census_s_count_r5_panels_on_s_pages_20261126.md",
         what="Track S の依頼(ユーザーの指示 11-26): S の492頁のうち Track Q の R5 の区画が在る頁の数。tools/census/s_r5_panels_count.py で数えた: 区画が在る 38(代表だけでも 38、2作品フォルダー)/ コマ枠のフォルダーが在る頁 437(R5 の対象外)/ 修正用の名前の枠フォルダーだけの頁 9 / 名前の候補 0枚 3 / 2枚以上 1 / 鉛筆漫画の別枠の時期の札 0 / 候補1枚で Q がまだ当てていない 4(4頁とも前の聞き取りで引いた頁)",
         why_not_yet="数えるだけ(S の頼み)。区画を列にするかは S がユーザーの承認を取ってから改めて頼む"),
    dict(path="inbox/note_qrs_e_a_is_a_label_not_a_delete_20261126.md",
         what="Track E の読み方の通達(写し): a の落とす札は層自身の画素の札で、合成からの削除ではない。合成から消すと読むとクリッピングで乗る 22,844層が消える。census で数え直して一致: 落とした土台 7,249 / 乗る 22,844(a も落とした 14,176・絵だ 17・未決 8,651・a の外 0)/ 全土台 12,760 / ベースマスクだけ 2,589・土台だけ 10,201・両方 2,559 / ベースマスクで a が落とさない 7(調査中に戻した層)",
         why_not_yet="読み方の通達で、列も版も動かない。census の側で a を合成の削除として使う器具は無い"),
    dict(path="inbox/note_q_census_q31_effect_layers_a3r_order_20261125.md",
         what="Track Q の Q31: 名前 effect の層 2,294(Q30 の一覧の効果線の推測 0 が 1,632・1 が 662、形式5 の24層を除く)に、黒消しの列(長方形の和・骨格・輪郭)と灰の統計の層の列を前と同じ器具で作る発注依頼。sha 一致・1,034頁・恒久除外 0・写しの組の遅い方の頁の層 246(畳んでいない)。ユーザー承認の上で抽出側へ発注済み(合成の既知セル19行が外れたら原稿の列を出さない)",
         why_not_yet="列の便が未着"),
    dict(path="data/census_full/guess/kakimoji_guess_20261125.csv",
         what="描き文字の層の推測の列(Track Q が Q30 の一覧と効果線の推測の列から計算。ユーザーの決定 11-25「推測の列として置く」)。11,402層: 名前の規則 N で 1 = 3,270 / effect の規則 E で 1 = 1,632・0 = 662 / 空 = 判じていない 5,838(フォルダー 3,762・.lip 1,040・下絵で始まる 962・形式5 48・空 22・テキスト 4)。sha 一致・値は書き換えていない。但し書き: 作者の20行(寄せて引いた標本)で E の 1 が描き文字 8/10(外れ 線画 1・黒消し 1)・E の 0 が効果線 5/5・N が描き文字 5/5、割合ではない / 名前 effect に黒消しが混ざる / 空は描き文字でないではない / 1層に描き文字と書き足しが混ざる層がある。**名前に描き文字の語の層は動きの線を含む**(作者の工程。ユーザーの決定 2026-11-28 で分類は「描き文字・動きの線」の1つ)。名前の層を描き文字だけの正解として引用しない",
         why_not_yet="推測の列なので公開の表に入れない。配るときは但し書きを添える。今の使い手は Track Q だけ"),
    dict(path="inbox/note_q_census_kakimoji_guess_column_20261125.md",
         what="Track Q の頼み: Q30 の2つの規則で描き文字の層を推測した列を census の列にするか決めてほしい(ユーザーの「OK」は方向。census での扱いはユーザーに聞いた)",
         why_not_yet="ユーザーの決定で推測の列として置いた(上の行)"),
    dict(path="data/census_full/q30d/q30_draw20_images_check_20261125.csv",
         what="Q30 の作者の20行の画の便(頁の合成 20 + 層 20、描けなかった 0、恒久除外 0、非表示の層 0)。sha 41 OK・発注の一覧と鍵が一致。頁の合成で描画できなかった層 11(7頁)・トーンを平らに 174・グラデーションを塗らない 46。Track Q の data へ写した",
         why_not_yet="使うのは Track Q(作者に渡す承認は Q が取る)。census の表には入れない"),
    dict(path="inbox/note_q_census_q30_draw20_images_order_20261125.md",
         what="Track Q の Q30 の作者の20行の画の発注依頼。40行・頁 20・層 20 はすべて Q30 の一覧の中(effect で推測 0 が 10・推測 1 が 5(対照)・名前に描き文字 5、どれも空でないラスタ。**訂正**: 発注の返事と前の版のこの行は「推測 0 の effect 15」と書いた —— 空の印の 0 を推測の値と読み違えた。前 15 → 後 10 + 5、Track Q の指摘で確かめた)・恒久除外 0・写しの遅い方 0・答えの在る層 0・sha 一致。ユーザー承認の上で抽出側へ発注済み",
         why_not_yet="画の便が未着"),
    dict(path="data/census_full/q30/q30_kakimoji_population_20261125.csv",
         what="Q30 の母集団の一覧(Track Q の頼み。tools/census/q30_kakimoji_population.py、構造 DB と既存の表をつないだだけ)。(a) 名前に描き文字の語 9,084層: 空の印(定義C、全 .clip の画素の便)1 = 337 / 0 = 3,898 / 印を付けられない 4,849(.lip 3,075・.clip のフォルダー 1,774)、フォルダー 3,762・テキスト 4・恒久除外 8・答えが在る 23。(b) 名前に effect で推測の列が 0・1 の 2,318層: 空 0、答えが在る 21。Track Q の data へ写した。**名前に描き文字の語の層は動きの線を含む**(作者の工程。ユーザーの決定 2026-11-28 で分類は「描き文字・動きの線」の1つ)。名前の層を描き文字だけの正解として引用しない",
         why_not_yet="使うのは Track Q。空の印は定義C の値で、a の理由(最初の1つだけ)では読まない。形式5 の空は調査中"),
    dict(path="inbox/note_q_census_q30_kakimoji_population_20261125.md",
         what="Track Q の Q30 の頼み: 描き文字の母集団の一覧(名前・祖先・種別・空の印・推測の列・恒久除外・答えの有無・写しの組)。新しい画素の列ではない",
         why_not_yet="上の表で返した"),
    dict(path="data/census_full/kakimoji_author_answers_20261125.csv",
         what="作者が層について描き文字と答えた行の一覧(Track Q の頼み。tools/census/kakimoji_author_answers.py、既に在る作者の答え6か所 534行を集めただけ)。描き文字と答えた 29層(名前の群: 描き文字の名前 18・effect 9・線画 1・その他 1)/ フキダシか描き文字の1つのボタン 3 / 描き文字の語でない文字 4 / 名前は描き文字で答えは別 6。畳んだ 4・落とした 機械の初期値 12・テキストの層 0・線画に直接と一言に在る層 0。Track Q の data へ写した。**名前に描き文字の語の層は動きの線を含む**(作者の工程。ユーザーの決定 2026-11-28 で分類は「描き文字・動きの線」の1つ)。名前の層を描き文字だけの正解として引用しない",
         why_not_yet="列にしない(寄せて引いた聞き取りの行で母集団の割合ではない)。名前で引ける887層は正解の数ではなく名前の下限の材料。使うのは Track Q の次の登録"),
    dict(path="inbox/note_q_census_kakimoji_author_answers_inventory_20261125.md",
         what="Track Q の頼み: 作者が描き文字と答えた層と、名前が描き文字で答えが別の層の一覧(散らばった答えを集める。新しい画素の列ではない)",
         why_not_yet="上の表で返した"),
    dict(path="data/census_full/guess/effect_line_guess_af3_20261125.csv",
         what="効果線の層の推測の列(Track Q が census 経由の線の列から計算、Q29 の当て方。ユーザーの決定 11-25「推測の列として置く」)。7,643層: 推測 1 = 1,139 / 0 = 3,620 / 空 = 判じていない 2,884(コマ枠の列が無い頁 1,767・コマの形が無い頁 548・描いた画素 0 が 498・コマの形の表に無い 59・線分 0 が 12)。sha 一致・値は書き換えていない。但し書き: 作者の20行(寄せて引いた標本)で誤り 1/9・3/20、名前の腕は 3/9・7/20、的中率ではない / 誤検出は背景の書き足し 2/20 / 空は効果線でないではない / vector の道具の層・.lip・アナログ原稿は範囲外",
         why_not_yet="推測の列なので公開の表に入れない。配るときは但し書きを添える。今の使い手は Track Q だけ"),
    dict(path="inbox/note_q_census_effect_line_guess_af3_column_20261125.md",
         what="Track Q の頼み: Q29 の当て方で効果線の層を推測した列を census の列にするか決めてほしい(ユーザーの「OK」は方向。census での扱いはユーザーに聞いた)",
         why_not_yet="ユーザーの決定で推測の列として置いた(上の行)"),
    dict(path="data/census_full/q29/q29_author_layer_answers_20261125.csv",
         what="Q29 の作者の20行の答えを層ごとに記録(Track Q の頼み。tools/census/q29_author_answers.py、答え20・落とした 0・選び直し 0)。作者の層の種類: 効果線 9 / 描き文字 3 / 線画のかきたし 2 / 背景の書き足し・かきたし 2(作者の表記が2通り、そのまま)/ ラフ 1(非表示の層)/ 線画 1 / 背景のベタ 1 / 黒消し 1。「どれでもない」を選んだ11行は作者の一言を種類として写した。腕の値は Q の列を写しただけ",
         why_not_yet="層の種類の列にはしない(20行はセルに寄せて引いた標本で母集団の割合ではない)。判定の列(推測)を頼むかは Q がユーザーに上げる"),
    dict(path="inbox/reply_census_q29_result_20261125.md",
         what="Track Q の Q29 の結果: 線の統計の腕は作者の20行で名前の腕より誤りが少ない(登録どおりの読み 1 対 3、どれでもないを効果線でないと読む n 20 で 3 対 7)。作者の答え20件の記録の頼み",
         why_not_yet="答えは上の表に記録した。判定の列の発注はまだ無い(ユーザーに上がる)"),
    dict(path="data/census_full/q29d/q29_draw20_images_check_20261125.csv",
         what="Q29 の作者の20行の画の便(頁の合成 20 + 層 20、描けなかった 0、恒久除外 0)。sha 41 OK・発注の一覧と鍵が一致。Track Q の data へ写した。非表示の層 1(画布の 80%、中身は未確認)",
         why_not_yet="使うのは Track Q(作者に渡すのは Q が別に承認を取る)。census の表には入れない"),
    dict(path="inbox/note_q_census_q29_draw20_images_order_20261125.md",
         what="Track Q の Q29 の作者の20行の画の発注依頼。40行・頁 20・恒久除外 0・sha 一致。うち 3頁はファイルの複製の遅い方(早い方は入っていない)。ユーザー承認の上で抽出側へ発注済み。census が数えた: Q11 の層の表 7,643層のうち複製の遅い方の頁の上の層 1,157(Q に伝えた)",
         why_not_yet="画の便が未着"),
    dict(path="data/census_full/q29/q29_r5_per_panel_layers_20261125.csv",
         what="Q29 の列の便(コマごとの線の列を R5 の区画で、161層を全部測った・測れなかった 0)。合成の既知セル 5項目とも合。sha 3 OK・層が発注の一覧と同じ順。Track Q の data へ写した",
         why_not_yet="使うのは Track Q。Q11 の列(コマ枠の列で測った)と混ぜずに置く(コマの形の出所が違う)"),
    dict(path="inbox/note_q_census_q29_r5_per_panel_order_20261125.md",
         what="Track Q の Q29: Q11 のコマごとの線の列を、コマ枠の列が無い 76頁・161層についてコマの形の代わりに R5 の区画で作る発注依頼。区画の画 76・sha 77 OK・恒久除外 0・複製の組の重なり 0。ユーザー承認の上で抽出側へ発注済み(合成の既知セルが外れたら原稿の列を出さない)",
         why_not_yet="列の便が未着"),
    dict(path="inbox/reply_census_q28_result_rule_not_usable_20261124.md",
         what="Track Q の Q28 の結果: 枠らしさの列の黒の割合と連結成分の数は、枠と線画が一体の層の見分けに使えない(作者の聞き取りで候補の的中 0、候補でない 18層の取りこぼし 0)。作者の答え: 名前の候補の1層は枠ではなくナレーション枠、別の1頁は枠の層が2枚重なる(枠の上に枠)",
         why_not_yet="列・印は作らない(規律13、Q の頼み)。作者の答え2件は名前の候補の当て違いの記録として置く"),
    dict(path="data/census_full/q28/q28_mixed_candidates_images_check_20261124.csv",
         what="Q28 の画の便(頁の合成 2 + 層 3、描けなかった 0、恒久除外 0)。sha 6 OK・発注の一覧と鍵が一致。Track Q の data へ写した",
         why_not_yet="使うのは Track Q。census の表には入れない"),
    dict(path="inbox/note_q_census_q28_mixed_candidates_images_order_20261124.md",
         what="Track Q の Q28(コマ枠と線画が一体の層の見分け)の画の発注依頼。2頁・層 3・恒久除外 0・sha 一致・複製の組は札の最も早い頁。ユーザー承認の上で抽出側へ発注済み。Q は census の枠らしさの列(黒の割合・連結成分の数)を候補に使い、作者の分類の再現は未確認(規律13、Q が確かめて返す)",
         why_not_yet="画の便が未着"),
    dict(path="inbox/note_q_census_panel_extraction_use_r5_20261124.md",
         what="ユーザーの指示(Track Q 経由、11-24): コマを抽出するときは Track Q の当て方 R5 を使う。範囲は名前の候補の枠の層がちょうど1枚の頁だけ。枠と線画が一体の層・書き込みの混ざる層は使えない(見分けは未)",
         why_not_yet="ユーザーの決定「記録だけ」: Q22 の区画は Q に置いたまま列にしない。要る track が出たら列にする"),
    dict(path="inbox/note_census_e_a_v9_applied_20261124.md",
         what="E が a の判定 v9 を独自に当てて census と一致(219,638 / 437,425 = 0.50212、v8 から動いた層ちょうど 7、すべて v7 で調査中)。ベースマスクの列と判定が食い違う 7層は、種類の札と除外の札が別物である実例として名乗る",
         why_not_yet="知らせだけで頼みは無い"),
    dict(path="data/census_full/a_verdict_v9_20261124.csv",
         what="a の判定 v9: ユーザーの決定(11-24「戻す」)で、v8 の名前の裁定が落とした調査中の 7層を v7 の判定に戻した。219,645 → 219,638 / 437,425(0.50213 → 0.50212)。曝露は動かない(7層とも土台でもクリッピングの層でもない)",
         why_not_yet="E の側で当てて数え直すのを待つ"),
    dict(path="data/census_full/version_material/q22_same_layer_image_pairs_20261124.csv",
         what="Track Q が測った数: Q22 の 146頁で、名前の候補の層の画が md5 で一致しファイルは違う頁の組 28。Q の母集団の中だけの数",
         why_not_yet="列にしない(層の画が同じでも同じ版とは限らない)。版の同定を作者に聞く材料として置く"),
    dict(path="data/census_full/q22/q22_pages_images_check_20261124.csv",
         what="Q22 の画の便(頁の合成 146 + 層 146、描けなかった 0、恒久除外で落ちた頁 0)。sha 293 OK・発注の一覧と鍵が一致。Track Q の data へ写した。層の画で画布の 78% を描いた層が 1つ(中身は未確認)",
         why_not_yet="使うのは Track Q(作者の判定の材料、作者に見せるのは乱数の 20頁で別に承認)。census の表には入れない"),
    dict(path="inbox/note_q_census_q22_pages_images_order_20261124.md",
         what="Track Q の Q22(当て方 R2 を名前の候補の頁の残り全部へ広げる)の画の発注依頼。146頁・一覧 292行・恒久除外 0・sha 一致・Q12/Q17/Q20 と重なり 0・複製の組は札の最も早い頁だけ。ユーザー承認の上で抽出側へ発注済み",
         why_not_yet="画の便が未着"),
    dict(path="inbox/note_q_census_q20_duplicate_pages_20261124.md",
         what="Track Q の記録: Q20 の 20頁に別の時期のフォルダーへ複製された頁が3組(Q12 にも1組)。census はファイルの sha256 が同じ頁の組の列を作って返した(全頁で組 1,569)。うち1組はファイルが違い、この列では引けない",
         why_not_yet="版の同定は作者に聞く材料。組のどれを採るかは決めていない"),
    dict(path="data/census_full/q20/q20_new_pages_images_check_20261124.csv",
         what="Q20 の画の便(頁の合成 20 + 層 20、描けなかった 0)。sha 41 OK・発注の一覧と鍵が一致。Track Q の data へ写した。層の画で画布の 76〜78% を描いた層が 3つ(中身は未確認)",
         why_not_yet="使うのは Track Q(作者の判定の材料)。census の表には入れない"),
    dict(path="inbox/note_q_census_q20_new_pages_images_order_20261124.md",
         what="Track Q の Q20(コマ割りの作り方を前提にした当て方を新しい 20頁で作者に判定してもらう)の画の発注依頼。一覧 40行・恒久除外 0・sha 一致・Q12/Q17 と重なり 0。ユーザー承認の上で抽出側へ発注済み。鉛筆漫画でない頁の代わりに清書の層の画素の有無で引いた(作者の分類の再現は未確認。聞き取りで落とす前提)",
         why_not_yet="画の便が未着"),
    dict(path="data/census_full/q17/q17_new_pages_images_check_20261123.csv",
         what="Q17 の画の便(頁の合成 20 + 層 20、描けなかった 0)。sha 41 OK・発注の一覧と鍵が一致。Track Q の data へ写した。頁の合成はトーン・グラデーションを平らに塗るか塗らない(抽出側の但し書き)",
         why_not_yet="使うのは Track Q(作者の判定の材料)。census の表には入れない"),
    dict(path="inbox/note_census_e_v8_confirmed_and_rounding_correction_20261123.md",
         what="E が a の判定 v8 と曝露を独自に数え直し census と一致(除外 219,645 / 437,425 = 0.5021。E の 0.5022 は丸めの訂正)。名前の裁定で移った 4,398層のうち v7 で理由の在った 9層(調査中として外していた 7・見えない素材 2)を E が名指しした",
         why_not_yet="知らせだけで頼みは無い。調査中だった 7層を名前の裁定から戻すかはユーザーに伝えて返事待ち"),
    dict(path="inbox/note_q_census_q17_new_pages_images_order_20261123.md",
         what="Track Q の Q17(新しい 20頁で回転・端点つなぎを作者に判定してもらう)の画の発注依頼。一覧 40行・恒久除外 0・sha 一致。ユーザー承認(11-23)の上で抽出側へ発注済み。別件で、Q12 の2頁(年代札の違う2つ)が頁の画も層の画もバイト単位で同じだったという Q の気づき",
         why_not_yet="画の便が未着。バイト一致の2頁は版の同定なので作者に問う材料として置く(名前や画素で決めない)"),
    dict(path="data/census_full/a_verdict_v8_20261123.csv",
         what="a の判定 v8: ベースマスクの裁定を当てた(215,247 -> 219,645 / 437,425、動いた 4,398)。E の数と一致",
         why_not_yet="E が a の正本として使う。census の公開の表には a を載せていない"),
    dict(path="data/census_full/a_clipping_base_v3_v8_20261123.csv",
         what="土台の札 v3(v8 の判定): a が落とした土台 7,249 の上の 22,844層は、落とした 14,176 / 除外しない 17 / 未決 8,651",
         why_not_yet="E の頼み。E の篩が印字に使う。a の点数は動かない"),
    dict(path="data/census_full/is_base_mask_20261123.csv",
         what="ベースマスク(それ自体に絵を持たない層)の列。作者が選んだ5つの名前のちょうど一致でフォルダーでない層、5,148層。クリッピングの土台の札とは別の列",
         why_not_yet="作者の裁定から作った。E が a の脚に使うかを決める。census の公開の表にはまだ入れていない"),
    dict(path="data/census_full/a_clipping_base_v2_20261123.csv",
         what="土台の札 v2: 乗っている層の a v7 の判定3列。a が落とした土台 4,710 の上の 9,569層は、落とした 7,658 / 除外しない 3 / 未決 1,908",
         why_not_yet="E の頼み。E の篩が印字に使う。a の点数は動かない"),
    dict(path="inbox/q13b_popout_art_layers_20261123.csv",
         what="Q13b の画の便(537枚、4,811層。sha 539本一致・鍵一致・描けなかった 0。外と中の清書の和は Q13 の画と全頁で一致)",
         why_not_yet="Q に回した。Q が合成の直しに使う。census の列には入れない"),
    dict(path="data/census_full/a_clipping_base_20261123.csv",
         what="a v7 の母集団 437,425層の、クリッピングの土台の札(土台 12,760層、乗る層 35,909、うち a が既に落とした土台 4,710)",
         why_not_yet="E の頼み。a を使う側が土台を合成から消さないための札。E がまだ a の表に入れていない"),
    dict(path="data/census_full/e_white_name_inventory_v2_20261123.csv",
         what="白い層の名前の棚卸し v2: 母集団の側の6列(全層 85,999、うち a v7 が既に落とした 12,151)",
         why_not_yet="E の名前の聞き取りの材料。聞き取りはまだ"),
    dict(path="data/census_full/base_mask_clipped_layers_20261123.csv",
         what="作者が名を挙げた背景のベースの3名前の層 4,263 に、クリッピングで乗っている層の数(3D は名前か種別で引いた下限)",
         why_not_yet="作者が「消していいの一語で処理すると矛盾が起きる、文脈を整理する」と言ったので、名前の裁定は確定として当てていない。E が問いを組み直す"),
    dict(path="data/census_full/e_white_name_inventory_20261123.csv",
         what="白さ >= 0.99 の raster の層 12,119 から a(v7)が落とした 7,240 と名前 white の 1 を引いた 4,878層の、名前ごとの棚卸し(異なる名前 135、上位20で 92.7%)",
         why_not_yet="E の頼みへの答え。E が多い名前から20行の名前の聞き取りを組む。まだ作者の答えは無い"),
    dict(path="data/census_full/white_hearing/answers_latest_20261123.csv",
         what="白い層の例外の聞き取りの答え(20問・24行): 除外してよい 8 / 別の区分 4 / 分からない 6 / どれでもない 2",
         why_not_yet="作者が「確信が持てない」「UI では判断しきれなかった」と言ったので暫定。根拠に使う前に聞き直すか作者の裁定を取る"),
    dict(path="data/census_full/white_exception_hearing_images_check_20261123.csv",
         what="白い層の例外の聞き取りの画の便(20層 x 4枚、sha 81本一致、鍵 20行一致)。聞き取りの画面を LAN に開いた",
         why_not_yet="作者の答えがまだ無い。答えが揃ったら行の数を突き合わせて E に返す"),
    dict(path="outbox/q13b_popout_art_order_20261123.csv",
         what="Q13b の発注の層の一覧(182頁・4,811層・画 537枚): コマ枠のフォルダーの外の清書 810 / 中の清書 3,231 / 外のフキダシ・描き文字 493 / 外のテキスト 277。中のフキダシ・描き文字 237 とテキスト 5 は入れずに数えた",
         why_not_yet="発注した(ユーザー承認)。画はまだ届いていない。フキダシ・描き文字は名前の当て方で、作者のコメント 24層を 24層とも拾うが、名前の無い層は拾えない"),
    dict(path="data/census_full/q13_line_layers_frame_side_20261122.csv",
         what="Q13 の画の清書の層 4,041(art の在る 160頁)が、DB の親子でコマ枠のフォルダーの中か外か。中 3,231 / 外 810 / 分からない 0。頁ごとの表つき",
         why_not_yet="Q の問いへの答え。外は「はみ出しうる」で画素のはみ出しではない。外の層だけの和の画は新しい発注が要り、まだ承認を取っていない"),
    dict(
        path="inbox/deliver_q13_synthetic_frames_20261122.md",
        what="**抽出側: Q13 の点検の材料(189頁のうち 182頁。IC1 外れ 7頁は頂点が読めないコマ枠のフォルダー)**",
        why_not_yet="sha 526/526・一覧と全行一致・多角形の数が DB と頁ごとに一致を census が確かめ、Q の data へ回した(census は画を開かない)",
    ),
    dict(
        path="inbox/note_census_e_white_hearing_list_20261122.md",
        what="**E: 白い層の例外の聞き取りの一覧(20層・16頁)**",
        why_not_yet="census が白さの列と照合(全一致・恒久除外 0)。ユーザーの承認(11-22)で抽出側へ画の発注(4枚組)。納品待ち",
    ),
    dict(
        path="inbox/note_census_e_white_known_cell_measured_20261122.md",
        what="**E: 白さの既知のセル(名前の印の層)を 0.90 で 96% 取り戻す。それでも規則は当てない(反証の条件は発火したまま)**",
        why_not_yet="知らせ(census への頼みは無い)。聞き取りの材料はユーザーの返事待ち",
    ),
    dict(
        path="inbox/note_census_e_white_column_all16_read_falsification_fired_20261122.md",
        what="**E: 白さの列 全16便を読み、登録の反証の条件が発火(規則を当てない・閾値を決めない)/ 頼み: 名前の印の列**",
        why_not_yet="名前の印は census の器具で引いて返した(印 2,549)。聞き取りの材料(10層)は E が発注せず、census がユーザーに聞く",
    ),
    dict(
        path="inbox/deliver_white_column_b05_b16_20261122.md",
        what="**抽出側: 白さの列 第5〜16便(116,481層)。全 312,614層がそろった**",
        why_not_yet="sha 13/13・一覧と全行一致・両方で描けた 147,038層の描いた画素は 11-14 と全部一致・既知の3層 3/3 を census が確かめ、E へ回した。census の表への統合はまだ",
    ),
    dict(
        path="inbox/reply_q_census_q13_two_decisions_20261122.md",
        what="**Q: Q13 の2つの決め(189頁のまま・2023b 以降は外したまま。ユーザーの決定)**",
        why_not_yet="ユーザーの承認(11-22)で抽出側へ発注した(頁 189・層の一覧 4,861)。納品待ち",
    ),
    dict(
        path="inbox/note_q_census_q13_synthetic_frames_order_20261122.md",
        what="**Q: Q13 の器具の点検の材料(コマ枠のフォルダーの在る頁 200 の枠・コマの多角形・絵の画)**",
        why_not_yet="census が頁を引いた(下書き 189頁)。200 に届かない・2023b 以降は DB のコマのマスクが読めず入らない、の2つを Q に返した。発注はその後でユーザーに聞く",
    ),
    dict(
        path="inbox/deliver_q12_trial20_images_20261122.md",
        what="**抽出側: Q12 の試しの 20頁の画(頁 20 + 層 197、描けなかった 0)**",
        why_not_yet="sha 218/218・一覧と過不足なし・非表示の印は census の列と一致を確かめ、Q の data へ回した(census は画を開かない)。頁の画はトーン・グラデーションで CSP と違う",
    ),
    dict(
        path="inbox/note_census_e_white_b01_b04_checked_two_decisions_20261122.md",
        what="**E: 白さの列 第1〜4便を独立に数え直し全部一致 / 読む前に2つ決めて登録(空は読み直さない・規則は raster の層だけ)**",
        why_not_yet="知らせ(census への頼みは無い)。抽出側への頼みも無い(列はそのまま)。E は 16便そろってから分布を読む",
    ),
    dict(
        path="inbox/deliver_white_column_b01_b04_20261122.md",
        what="**抽出側: 白さの列 第1〜4便(196,133層、全体の 63%)**",
        why_not_yet="sha 5/5・一覧と全行一致・両方で描けた 88,315層の描いた画素は 11-14 と全部一致を census が確かめ、E へ回した。コマ枠のフォルダー 6,075層は描き方が 11-14 と違う。既知の3層は後の便。第5〜16便待ち",
    ),
    dict(
        path="inbox/note_q_census_q12_trial20_images_order_20261122.md",
        what="**Q: Q12 の試しの 20頁の画(頁の合成 20 + 大きい層 197)を抽出側へ**",
        why_not_yet="ユーザーの承認(11-22)で抽出側へ発注した。一覧は census が照合(Q12 の母集団の中・恒久除外 0・該当層と過不足なし)。納品待ち",
    ),
    dict(
        path="inbox/note_q_census_manga_illust_pages_20261122.md",
        what="**Q: Q12 の和の頁ごとに漫画かイラストかの表の値(当てた単位つき)**",
        why_not_yet="返した(既存の表の引き直し)。和 387頁、作品フォルダーの完全一致 370、表に無い 17 は全頁モノクロで聞かなかったフォルダー。作者の答えがイラスト 51 → 残り 336",
    ),
    dict(
        path="inbox/note_q_census_finished_pages_list_20261122.md",
        what="**Q: コマ枠フォルダーの無い頁ごとの名前の段の層の数(完成原稿の頁を引くため)**",
        why_not_yet="返した(census の器具で引いただけ)。4,531頁のうち清書の層が在る頁 331。Q の確かめは 8/10(外れた2頁はカラーイラスト)",
    ),
    dict(
        path="inbox/deliver_q_frame_likeness_20261121.md",
        what="**抽出側: 枠らしさの列(コマ枠フォルダーの無い頁のラスター層 28,139 + 陽性の対照 189、IC1 は一辺 15 で 4/4 合)**",
        why_not_yet="点検した(sha256 3/3、層の鍵は一覧と集合も並びも全行一致、重複 0、飛ばした・読めなかった 0)。Q へ回した。紙の層が無い頁の行 568 は順を数えていない(抽出側の数)。読むのは Q",
    ),
    dict(
        path="inbox/reply_census_s_h1_layers_ack_20261121.md",
        what="**S: census の表を受け取った / 層が少ない頁の数は S の取り違えで撤回 / 門の値の発注は今は要らない**",
        why_not_yet="受けた。census の側で直すものは無い",
    ),
    dict(
        path="inbox/note_census_s_h1_sketch_layers_not_in_pairs_20261121.md",
        what="**S: 対 v6 の下絵の側に入らなかった下絵名の層(H1 の作者の答えから)・層の少ない頁の問い**",
        why_not_yet="返した(census の器具で突き合わせただけ)。v6 の下絵は頁に1層だけ選ぶ規則。492頁で外れた下絵名の層 1,623 = フォルダー 713 / 画素なし 177 / 選ばれた層より多い 13 / 選ばれた層以下 720。層が4以下の頁は 0(S の数え方を問い返した)",
    ),
    dict(
        path="inbox/receipt_census_white_column_20261121.md",
        what="**抽出側: 白さの列の受領(器具 6f9102b、IC1 の既知3層は一致。Q の枠らしさの原稿の後に自動で始まる)**",
        why_not_yet="納品待ち(Q の枠らしさの原稿が残り約20時間の推定、その後ろ)",
    ),
    dict(
        path="inbox/note_census_e_white_column_spec_20261121.md",
        what="**E: 白さの列の仕様(白い塗りの層の規則の材料。在る器具の列を全 .clip の層へ、閾値は決めない)**",
        why_not_yet="ユーザーの承認(11-21)で抽出側へ発注した(`push_census_order_white_column_20261121.md`、312,614層 = 11-14 の画素の表 312,762 − 恒久除外の頁 148)。Q のコマ枠らしさの後ろ。納品待ち",
    ),
    dict(
        path="inbox/note_census_e_asks_cpg_stage1_column_list_20261121.md",
        what="**E: .cpg 第1段の列の一覧と埋まり率の問い**",
        why_not_yet="返した(層名 381,768/381,893、種別は拡張子の13種、トーンの属性の列は無い)。.cpg の層名の棚卸しは優先度低(ユーザー 11-21)",
    ),
    dict(
        path="inbox/note_census_foundation_e_on_hold_until_comicstudio_20261121.md",
        what="**E: 待ちに入った(ユーザーの裁定)/ ComicStudio の便で起こしてほしい**",
        why_not_yet="前提の2点(.cpg と .lip の取り違え、画素の便は 11-14 に到着済み)を返し、E が受け入れた(`note_census_foundation_e_accepts_the_correction_20261121.md`)。ComicStudio の便が来たら E を起こす",
    ),
    dict(
        path="inbox/deliver_comicstudio_structure_stage1_20261120.md",
        what="**抽出側: ComicStudio の構造の第1段 全頁(頁 4,852・層の行 381,893。画布・名簿・種類。重なり順・入れ子・表示ほかは全行 不明)**",
        why_not_yet="点検した(sha256 3/3、頁は 10-30 の在庫と 4,852 全部一致、試しの25頁と値が同じ、縦横比 4,844 合・0 外れ・8 不明)。母集団・構造 DB には入れない(ユーザーの決定は母集団に入れるだが、不明の列の答え合わせが先。CSP の実験待ち・優先度低)",
    ),
    dict(
        path="inbox/reply_q_census_frame_likeness_ic1_fix_20261120.md",
        what="**Q: 枠らしさの IC1 の直し —— 閉じる処理は一辺 15 を主(一辺 7 も残す)、陽性の対照は辺を線で引く、94頁のまま**",
        why_not_yet="抽出側へ回した。IC1 を数え直して合なら原稿へ(ComicStudio の後)。納品待ち",
    ),
    dict(
        path="inbox/reply_census_q_frame_likeness_ic1_20261120.md",
        what="**抽出側: 枠らしさの IC1(合成の頁 4つ)—— 3 合・1 外れ(閉じる処理の大きさ)**",
        why_not_yet="Q へ回した。閉じる処理の大きさと陽性の対照の描き方は Q が決める。陽性の対照は選んだ100頁のうち行の残る94頁(census の便の書き方の誤りを記録)。原稿は未走",
    ),
    dict(
        path="inbox/reply_q_census_frame_likeness_order_check_20261120.md",
        what="**Q: 枠らしさの発注の写しを確かめた(数一致、このままでよい)**",
        why_not_yet="受けた。raster 層が0の頁 453 と、mask_fill・画像素材を外したことは Q の弱みとして Q が記録",
    ),
    dict(
        path="inbox/note_q_census_frame_likeness_order_20261120.md",
        what="**Q: コマ枠フォルダーの無い頁の層ごとの枠らしさの画素の列(発注1)**",
        why_not_yet="**抽出側に発注した**(ユーザー承認)。主 28,139層・4,531頁(raster、描いた画素あり)+ 陽性の対照 100頁・189層。IC1 を先に。納品待ち",
    ),
    dict(
        path="inbox/reply_census_comicstudio_structure_stage1_trial_20261120.md",
        what="**抽出側: ComicStudio の構造の第1段の試し 25頁(頁の画布・層の名簿・層の種類。重なり順・入れ子・表示ほかは不明)**",
        why_not_yet="点検した(sha256 4/4、25頁とも在庫に当たる、縦横比 25/25)。全頁へ進めと返した。不明の列の答え合わせの相手はユーザーが考え中。母集団には入れない",
    ),
    dict(
        path="inbox/note_census_r_q_d_suspect33_population_wording_and_ancestor_miss_20261120.md",
        what="**E: 3D の疑い 33層の鍵の便の母集団の一文が誤り(祖先で選んだ組ではない)/ 祖先のフォルダー名は何を描いたかを当てない(1/8)**",
        why_not_yet="**直した**: 鍵の便の一文を「名前が線画で 3D の疑いが付いた33層」に戻し、前の文面を残して R・Q・D・基盤・E に配り直した。鍵の数字は変わらない。祖先のフォルダー名を何を描いたかの代用列にしない(規律13)",
    ),
    dict(
        path="inbox/note_census_r4_film_rule_adopt_20261120.md",
        what="**R: R4 の決まり F(名前なし かつ 膜 → あたり+下絵)を census の流れに入れる(ユーザーの決定)**",
        why_not_yet="**入れた**: `name_rule_film` v1 を全層 312,762 に当てた(F が言う層 6,560、確かめた母集団の中 2,733)。的中は census が引き直して 18/20・下限 0.683、取りこぼしは測っていない。下絵の発注は v1 で引く",
    ),
    dict(
        path="inbox/note_q_r4_film_effect_colour_layers_20261120.md",
        what="**R → Q の写し: 薄いエフェクト・彩色の層が膜に混ざる件は Q へ(ユーザー)**",
        why_not_yet="写しとして受けた。census の手当ては v1 の添え書き(外れの向き)だけ。Q から列の頼みが来たら別に",
    ),
    dict(
        path="inbox/deliver_r4_film_nashi_images_20261120.md",
        what="**抽出側: R4 の聞き取り 30層 × 3枚(画は原稿の画素を含む)**",
        why_not_yet="**R へ回した**(sha256 92/92、鍵は発注の一覧と一致)。白い層 3つは層の画が真っ白。census の列には入れない。作者に渡す前のユーザーの承認は R から",
    ),
    dict(
        path="inbox/note_q_census_rasterized_frames_inventory_20261120.md",
        what="**Q: ラスタ化したコマ枠の頁の棚卸し(既存の記録で。新しい列の発注ではない)**",
        why_not_yet="**記録で答えた**: フォルダー在る 2,674 / 無い 4,984頁(.clip、恒久除外の後)。無い頁の「コマ N」型の名 225層・217頁(候補で正解ではない)。両方在ると言える記録は無い。形 0 の 224頁 = 断面に無い 177 + 除いた名の行だけ 47",
    ),
    dict(
        path="inbox/note_census_order_r4_film_nashi_sample_and_hearing_20261120.md",
        what="**R: R4 —— name_rule なしの層の膜/膜でないの数え上げと30層の標本・聞き取りの表**",
        why_not_yet="**数えて引いた**(門の後 22,111層 = 膜 2,733 / 膜でない 19,378、標本 20+10、種 0)。同じ作品の単位の門はユーザーが足した。30層の画は抽出側に発注(ユーザー承認)、納品待ち。作者に渡す前のユーザーの承認は R から",
    ),
    dict(
        path="inbox/reply_all_succor_spread_pairs_decision_20261120.md",
        what="**基盤: 見開き3頁の新しい対(見開きの組を標準に、v6 は書き換えない。ユーザー)**",
        why_not_yet="census の列には入れない(対の版は使う track が登録で決める)。抽出側の納品の本文は写しとして受けた",
    ),
    dict(
        path="inbox/reply_census_game_session_name_20261120.md",
        what="**基盤: ゲーム側のセッションの名(Remote Control。名は変わるので毎回引く)**",
        why_not_yet="記録した。ゲーム側の最初の便に受信箱の path が書かれる。.20 → .34 の SCP は未確認 —— 便が来なければユーザーに知らせる",
    ),
    dict(
        path="inbox/reply_census_external_game_project_20261120.md",
        what="**基盤: 外部のゲーム制作プロジェクトと census の往復を開く(ユーザー)。研究と混ぜない5点**",
        why_not_yet="**census の手順に入れた**: game_* の便名で分け、研究の台帳・母集団・列に入れない。画像を渡すのも抽出側への発注も毎回ユーザーの承認。恒久除外はゲーム向けにも効かせる。ゲーム側の最初の便待ち",
    ),
    dict(
        path="inbox/deliver_r_film_layers_rgba_20261120.md",
        what="**抽出ツール: 膜の層 34 + 対照 8 の α を残した層の画と頁のプレビュー(PNG 84枚)と点検の表**",
        why_not_yet="**sha256 85/85 一致、一覧と42行とも一致、画素の数は R の列 v2 と全層一致。R へ写した(census は画を開いていない)**。頁のプレビューに非表示の層は写らない。画と α のグラフをユーザーに見せるのは R",
    ),
    dict(
        path="inbox/deliver_q11_per_panel_v2_20261120.md",
        what="**抽出ツール: Q11 のコマごとの線の列 v2(マスクの読めなかった355頁・723層をベクターからのコマの形で測り直し)**",
        why_not_yet="**sha256 2/2 一致、鍵は一覧と全行一致、前の便から変わった行は 723(残りは同じ)。表を Q へ写した**。取り戻せなかった頁・層 0。コマの形を使えた層 3,875 → 4,598。ベクターからの形は面積が 0.04〜0.5% 大きい。採点は Q",
    ),
    dict(
        path="inbox/reply_s_v6_manifest_leftover_is_unzip_decoding_20261120.md",
        what="**基盤 → S(写し): v6 の manifest の余る20頁は、zip の展開で名前が化けたため。納品は正しい**",
        why_not_yet="記録だけ。census の name_rule の表は QC 表 v6 から引いたので影響なし",
    ),
    dict(
        path="inbox/reply_census_s_name_rule_for_v6_pairs_20261120.md",
        what="**S: 対 v6 の線画・下絵の層すべてに name_rule を引いてほしい**",
        why_not_yet="**census が器具 s_v6_pairs_name_rule.py で引いて S へ写した**(1,726頁・27,620層、落とした 0)。ok の 1,442頁で (清書, 下絵) が 492、線画の側が下絵 17 —— S の数と一致。率は便A の答えのもので v6 では測っていない",
    ),
    dict(
        path="inbox/reply_foundation_s_v6_manifest_ng_leftover_20261120.md",
        what="**S → 基盤(写し): 対 v6 の manifest に、名簿 v2 で落とした20頁が残っている**",
        why_not_yet="記録だけ。census の器具は QC 表 v6 から引くので20頁は入らない。抽出側へ回すかは基盤の判断",
    ),
    dict(
        path="inbox/reply_all_wake_add_track_s_20261120.md",
        what="**基盤: SendMessage で起こす対象に Track S を加えた(ユーザー「しばらく常駐させるつもりなので直して」)**",
        why_not_yet="**census の手順に入れた**: S 宛ての便を置いたら1行で起こす。名は tmux 名で照らす。受領の知らせは要らない",
    ),
    dict(
        path="inbox/note_census_order_r_film_layers_rgba_images_20261120.md",
        what="**R: 「膜の層」34層 + 対照8層の α を残した層の画と頁のプレビュー(42層・17頁)**",
        why_not_yet="**ユーザーに確かめて「発注してよい」。一覧の鍵は R の列 v2 と一致、恒久除外 0。抽出側へ発注し着弾を確かめた**(push_census_order_r_film_layers_rgba_20261120.md)。納品待ち",
    ),
    dict(
        path="inbox/reply_q_census_q11_vector_frame_check_pass_20261120.md",
        what="**Q: ベクターからのコマの形の答え合わせは合(線は値を見た後と Q の登録に明記)**",
        why_not_yet="**抽出側へ 355頁・730行を流すよう回し、着弾を確かめた**(push_census_q11_vector_frame_go_20261120.md)。v2 の納品待ち",
    ),
    dict(
        path="inbox/deliver_q11_vector_frame_check_20261120.md",
        what="**抽出ツール: Q11 のコマの形のベクターからの取り戻し —— 答え合わせ(10頁・17枠・45形)**",
        why_not_yet="**sha256 1/1 一致。表を Q へ写した**。IoU は最小 0.9948、形の数は17枠とも同じ。合否は Q が判じる。合なら 355頁・730行を流す(11-20 の承認の範囲)",
    ),
    dict(
        path="inbox/note_q_foundation_rasterized_panel_frames_theme_20261120.md",
        what="**Q → 基盤(写し): 新しいテーマの候補 —— ラスタ化したコマ枠からコマ領域を推測する(ユーザー。track はまだ起こさない)**",
        why_not_yet="記録だけ。優先順位はユーザーが効果線の成果を見て決める。census への頼みは無い",
    ),
    dict(
        path="inbox/note_q_census_q11_vector_frame_recovery_20261120.md",
        what="**Q: Q11 のマスクの読めない355頁・723層のコマの形を、ベクターの枠線から取り戻す便(答え合わせを先に)**",
        why_not_yet="**ユーザーに確かめて「発注してよい」。抽出側へ発注し着弾を確かめた**(push_census_order_q11_vector_frame_recovery_20261120.md)。コマ枠のフォルダーの無い頁は母集団の外(ユーザーの決定、Q 経由)。納品待ち",
    ),
    dict(
        path="inbox/deliver_q11_per_panel_20261120.md",
        what="**抽出ツール: 効果線 Q11 のコマごとの線の列(層 × コマ 9,114行、層 7,643行)と IC1**",
        why_not_yet="**sha256 3/3 一致、鍵は一覧と全行一致。Q へ写した**。IC1 は5項目とも合。コマの形は抽出側の手元の版(10-26 の断面より後の直しを入れたもの)で、census の 11-19 の答えの数とは版が違う(どちらも撤回しない)。コマの形を使えた層 3,875。マスクの読めない355頁をベクターから取り戻すかは Q が決める。採点は Q",
    ),
    dict(
        path="outbox/reply_census_q_q11_routed_20261120.md",
        what="**census → Q: Q11 の列を写した。版の違いと、355頁の取り戻しの判断を知らせた**",
        why_not_yet="Q の答え待ち。取り戻しの便はユーザーに確かめてから",
    ),
    dict(
        path="inbox/reply_track_s_opened_20261119.md",
        what="**基盤: Track S `cleanup-delta` を新設(下絵から線画への対の差。ユーザーの決定)。Track R は閉じずに置く**",
        why_not_yet="**census の宛先に S(`../lineart-cleanup-delta/inbox/`)を加えた**。S は層の素性・清書/下絵の選別・恒久除外・split_unit を census から取る。S への便は SendMessage でなく受信箱に置くだけ。S からの頼み待ち",
    ),
    dict(
        path="inbox/note_q_census_q11_per_panel_order_20261119.md",
        what="**Q: 効果線 Q11 の「コマごとの線」の列(層 × コマ、7,643層、IC1 合成の頁)。Q10 の束の便は使わない**",
        why_not_yet="**ユーザーに確かめて「発注してよい」。抽出側へ発注し着弾を確かめた**(push_census_order_q11_per_panel_20261119.md)。納品待ち",
    ),
    dict(
        path="inbox/note_census_r_q_suspect33_3d_ruling_answers_20261119.md",
        what="**E: 3D の疑い 33層の作者の裁定 33/33(線の出どころ × 何を描いたか)**",
        why_not_yet="**答えの鍵は33行とも一致。census が裁定の鍵を埋めて R・Q・D へ配った**(裁定の鍵の 11-19 版)。3D 由来 5(出した4・なぞった1)、人が描いた 20、判定保留 8。a は動かない",
    ),
    dict(
        path="inbox/note_q_census_panel_frames_inventory_20261119.md",
        what="**Q: コマの枠の材料は在るか(効果線の束をコマごとに分けるため)。Q9 の 7,643層のコマのフォルダーの内訳、またがる数の見込み**",
        why_not_yet="**census が構造 DB の koma_frames と祖先から調べて返した**(reply_census_q_panel_frames_inventory_20261119.md)。コマのフォルダーの中・形1つ 1,432 / 外 3,834。またがる数は範囲の在る 1,019層だけの見込み。全層には新しい画素の列が要る(発注はユーザーの承認の後)",
    ),
    dict(
        path="inbox/reply_q_census_q10_ic1_fix_20261119.md",
        what="**Q: Q10 の IC1 の直し(止める決まり 0.3、平行線3束の図形を足す)**",
        why_not_yet="**ユーザーに確かめたところ承認ではなく「束は分離して考える必要がある」との答え。直しの便は出さず、言葉を逐語で Q へ回し、抽出側には流さず待つよう伝えた**(reply_census_q_q10_user_bundles_separate / push_census_q10_hold)。Q の登録の見直し待ち",
    ),
    dict(
        path="inbox/deliver_q10_bundle_ic1_fail_20261119.md",
        what="**抽出ツール: Q10 の束の列の IC1 —— 乱数の線が外れ(bundle_frac_4 0.678 > 0.6)、原稿の列は止めた**",
        why_not_yet="**sha256 2/2 一致。表を Q へ写した**。種10通りで 0.576〜0.772。直し方(期待を変える / 止める決まりを足す)は Q が決める。決まったら IC1 を流し直す",
    ),
    dict(
        path="outbox/reply_census_q_q10_ic1_fail_20261119.md",
        what="**census → Q: Q10 の IC1 の外れを回した。直し方を Q が登録に書いて決める**",
        why_not_yet="Q の答え待ち。直しの便はユーザーに一言確かめてから出す",
    ),
    dict(
        path="inbox/note_q_census_q10_bundle_order_20261119.md",
        what="**Q: 効果線 Q10 の「束」の列(平行・集中の束を最大4つ、7,643層、IC1 5つ)**",
        why_not_yet="**ユーザーに確かめて「発注してよい」。抽出側へ発注し着弾を確かめた**(push_census_order_q10_bundle_20261119.md)。納品待ち",
    ),
    dict(
        path="inbox/deliver_r_line_columns_v2_20261119.md",
        what="**抽出ツール: 426層の列の流し直し v2(B〜D の α ≥ 8 版 `_a8`、線幅の枠の直しを426層にそろえた、IC 12行にも `_a8`)**",
        why_not_yet="**sha256 2/2 一致、鍵・組・並びとも一覧と全行一致。R は抽出側から直接写しを受けた**。前便は上書きせず v2 が置き換え。枠の直しで値が動いたのは11層(w_med 4・w_p90 10、前後は本文に名前付きで印字)。α 1〜7 が主の26層は α ≥ 8 で塊が数百〜1万超(細かい点が残るおそれ、推定)。採点は R",
    ),
    dict(
        path="inbox/note_census_order_r_line_columns_rerun_a8_and_width_fix_20261119.md",
        what="**R: 426層の列の流し直し(B〜D を α ≥ 8 でも、線幅の直しを426層にそろえる、IC にも α ≥ 8)を1便で**",
        why_not_yet="**ユーザーに確かめて「発注してよい」。抽出側へ発注し着弾を確かめた**(push_census_order_r_line_columns_rerun_20261119.md)。納品待ち",
    ),
    dict(
        path="inbox/deliver_r_line_columns_20261119.md",
        what="**抽出ツール: R の 426層(段のラベル 325・資料の下絵 68・3D の疑い 33)の線の質と線の数の列、合成の図形 12行**",
        why_not_yet="**sha256 2/2 一致、鍵・組・並びとも一覧と全行一致。R は抽出側から直接写しを受けた**。測れなかった層 0。α > 0 が半分を超える31層は紙の形を測った値。線幅の枠の直しは pos 1 だけ。採点は R",
    ),
    dict(
        path="outbox/reply_census_r_line_columns_arrived_20261119.md",
        what="**census → R: 426層の列の点検は合格。α ≥ 8 の測り直しと線幅をそろえる測り直しが要るか R が決める**",
        why_not_yet="流し直しは新しい発注なので、要るならユーザーの承認の後。R の答え待ち",
    ),
    dict(
        path="outbox/reply_census_q_q9_junction_routed_20261119.md",
        what="**census → Q: Q9 の分かれ目の列を写した。抽出側が足した三角取りの手を Q が判じる**",
        why_not_yet="ひげ切りだけの値は無い(要るなら旗を足して流し直し、発注はユーザーの承認の後)。Q の読み待ち",
    ),
    dict(
        path="inbox/deliver_q9_junction_20261119.md",
        what="**抽出ツール: 効果線 Q9 の追加の列(芯の分かれ目・端点・塊、7,643層)と直した IC1**",
        why_not_yet="**sha256 3/3 一致、pos と鍵は一覧と全行一致。Q へ写した**。測った 7,145 / 飛ばした 498(前回の線の列で描いた画素 0)。IC1 は判定のある6つとも合。抽出側が Q の指定に無い「芯の三角の角を取る」手を足した —— 入れてよいかは Q が判じる。採点は Q",
    ),
    dict(
        path="inbox/note_census_e_ask_for_suspect33_order_list_columns_20261119.md",
        what="**Track E: 3D の疑い 33層の一覧の列(層の名前・祖先)を画面の文脈に使いたい**",
        why_not_yet="**一覧を E へ写した**。答えの列の名が決まったら鍵の表を合わせる",
    ),
    dict(
        path="inbox/note_census_order_r_line_quality_and_line_count_columns_20261119.md",
        what="**Track R: 段のラベルの付いた層ほか 426層の、線の質と線の数の列の頼み(+ α の区間の追補)**",
        why_not_yet="**ユーザーの承認(11-19)で抽出側へ発注した**(426層、重なり 0・恒久除外 0)。納品待ち",
    ),
    dict(
        path="inbox/deliver_q9_junction_ic1_fail_20261118.md",
        what="**抽出ツール: Q9 の追加の列 —— IC1 で2つ外れ、原稿の列は流していない**",
        why_not_yet="**Q の直し(ひげを 10px 以下で切る・集中線の空けを 300 に)を抽出側へ回した**。やり直しの納品待ち",
    ),
    dict(
        path="inbox/reply_q_census_q9_junction_ic1_fix_20261118.md",
        what="**Track Q: IC1 の外れは Q の図形の指定の誤り。直しの指定**",
        why_not_yet="**抽出側へ回した**",
    ),
    dict(
        path="inbox/deliver_housei_succor_work_rule_20261118.md",
        what="**抽出ツール → 基盤: 作品2つの作品専用の版の写し**",
        why_not_yet="**読んだ。3D の疑いの印は 29層で、census の 33層のうち4層は保留した見開きの頁の層**(裁定は 33層のまま)",
    ),
    dict(
        path="inbox/reply_all_wake_by_sendmessage_20261119.md",
        what="**基盤: 通達を置いたら起きている相手に SendMessage で知らせる(ユーザーの決定)**",
        why_not_yet="**読んだ。この便から使っている**",
    ),
    dict(
        path="inbox/note_census_r_q_im85_ruling_closed_68_of_68_shiryou_and_rough_20261118.md",
        what="**Track E: 資料のフォルダーの下絵 85層の裁定が終わった(68層とも 資料 × ラフ・下絵)。a は 0.4921 のまま**",
        why_not_yet="**裁定の表に入れた。2軸の答えを頁・層に結び直して R・Q へ配った**(68行、重なり 0)。a の新しい版は作らない",
    ),
    dict(
        path="inbox/deliver_succor_3d_suspect33_images_20261118.md",
        what="**抽出ツール: 3D の疑いの線画 33層 × 3枚の画(作者の裁定の画面のため)**",
        why_not_yet="**sha256 101/101 一致、点検の表は一覧と順・鍵とも一致。E へ写した**。裁定の答え待ち(答えは census の非公開の鍵の表に持ち R・Q・D へ配る)",
    ),
    dict(
        path="inbox/note_census_e_takes_the_3d_suspect33_ruling_screen_20261118.md",
        what="**Track E: 3D の疑い 33層の裁定の画面は E が作る(ユーザーの指示)**",
        why_not_yet="**画を E へ写した**",
    ),
    dict(
        path="inbox/note_census_q_r_im85_round1_all_shiryou_and_two_axis_doubt_20261118.md",
        what="**Track E: 資料のフォルダーの下絵 第1便 50層は全部「資料」(a は 0.4921 のまま)/ 作者が問いの軸の混ざりを指摘**",
        why_not_yet="**裁定の表に入れた**(資料は用途の答え、絵でないと読まない)。第2便 18層と見た目の列は E で進行中",
    ),
    dict(
        path="inbox/note_r_census_q_two_axis_purpose_and_look_decided_in_e_20261118.md",
        what="**Track E: 聞き取りのボタンを2列に(用途 × 見た目)**",
        why_not_yet="**読んだ。census の聞き取りの表を作るときも、用途の答えを見た目の列に流用しない**",
    ),
    dict(
        path="inbox/note_q_census_q9_junction_order_20261118.md",
        what="**Track Q: 効果線 Q9 の追加の列(細線化の分かれ目。ユーザーの承認あり)**",
        why_not_yet="**抽出側へ発注した**(一覧は前回と同じ。合成の図形が先)。納品待ち",
    ),
    dict(
        path="inbox/note_census_e_name_rule_for_sketch_line_orders_and_ruling_screen_to_e_20261118.md",
        what="**Track R: 下絵・線画の発注は name_rule で引く(ユーザーの決定)/ 3D の疑い 33層の裁定の画面は E が作る**",
        why_not_yet="**率を census の表で引き直して一致**(清書 32/34、下絵・あたり 13/13・取りこぼし 13/26)。裁定の表に入れた。次の下絵・線画の発注から manifest に引いた規則と率を書く。33層の画は届いたら E へ",
    ),
    dict(
        path="inbox/deliver_shiryou_folder_sketch_im85_images_20261118.md",
        what="**抽出ツール: 資料のフォルダーに入った下絵 68層 × 3枚の画(作者の求めの裁定画面のため)**",
        why_not_yet="**sha256 206/206 一致、一覧と順・鍵とも一致。E へ写した**。裁定の画面と作者の答え待ち(答えが来たら a の落とす数の前後を印字)",
    ),
    dict(
        path="inbox/deliver_ruler_kind_20261118.md",
        what="**抽出ツール: 定規の種類の表(4,466層・2,539頁。種類・形の値・指されていない定規)**",
        why_not_yet="**sha256 6/6 一致、一覧と順・鍵とも一致。Q へ写した**。棚卸しの ruler_value は種類ではなく頁の中の通し番号と分かった。指されていない定規のうち5は一覧の外のテキストの層",
    ),
    dict(
        path="inbox/deliver_q9_line_stats_20261118.md",
        what="**抽出ツール: 効果線 Q9 の線の列(7,643層)と合成の図形 IC1**",
        why_not_yet="**sha256 4/4 一致。行の並びは違うが pos と鍵は全行一致。Q へ写した**。IC1 は6つとも期待どおり。採点は Q",
    ),
    dict(
        path="inbox/reply_census_3d_by_ruling_20261118.md",
        what="**基盤: 名前で引けない 3D は作者の裁定で決める(ユーザーの決定)。ある作品の 3D の疑いの 33層を裁定の表に**",
        why_not_yet="**33層・16頁の一覧を引き直した(数は一致)。ユーザーの承認で 1便・3枚の組の画を抽出側へ発注した**。画と裁定の画面(E か R)と答え待ち",
    ),
    dict(
        path="inbox/push_housei_succor_custom_run_order_20261118.md",
        what="**基盤 → 抽出ツール: 作品2つの作品専用の版の発注の写し**",
        why_not_yet="**読んだ。census の作業は上の 33層の裁定の表だけ**",
    ),
    dict(
        path="inbox/note_census_2017copy_same_work_question_20261117.md",
        what="**Track R: R1 の負の対照が発火した評価の側の作品フォルダーは、学習の側の作品と同じか**",
        why_not_yet="**答えた**: 記録では結び付かない(同じバイト 0 / 頁 ID 0 / 版の裁定で単独)→ 作者に聞いて **「別の作品」**(11-18)。裁定の表に入れた",
    ),
    dict(
        path="inbox/note_q_census_q9_line_stats_order_20261117.md",
        what="**Track Q: 効果線 Q9 の線の列(7,643層、LSD の線分・向き・集まり)の発注の頼み(ユーザーの承認あり)**",
        why_not_yet="**一覧を確かめて抽出側へ発注した**(重複 0 / 恒久除外 0 / 棚卸しの 6,919行は全部 census の表に在る)。合成の図形 IC1 が先。納品待ち",
    ),
    dict(
        path="inbox/note_foundation_r1_result_20261117.md",
        what="**Track R: R1 の結果(C1・C2 とも届かない。予測列は出さない)の写し**",
        why_not_yet="**読んだ。census の作業は上の問い合わせだけ**",
    ),
    dict(
        path="inbox/note_q_e_kind_candidates_after_a_v7_20261117.md",
        what="**Track Q → E: a v7 の後に残る層の種類(filter・gradation・3D)の写し**",
        why_not_yet="**読んだ。判断は E。数の出し直しを頼まれたら census が出す**",
    ),
    dict(
        path="inbox/note_q_r_bundle_b_complete_r1_runnable_20261117.md",
        what="**Track Q → R: 便B がそろって R1 を走らせられるの写し**",
        why_not_yet="**読んだ。census の作業は無い**",
    ),
    dict(
        path="inbox/note_q_census_effect_lines_inventory_20261117.md",
        what="**Track Q: 次の区分は効果線(流線・集中線)。定規の印・名前・種別・時期・作者の答えの棚卸しの頼み**",
        why_not_yet="**棚卸しを返した**(定規の印 4,466 層。作者の答え 9層)。**定規の種類はユーザーの承認(11-17)で抽出側へ発注した**(4,466層の一覧)。表の納品待ち",
    ),
    dict(
        path="inbox/reply_q_census_3d_prefill_ack_20261117.md",
        what="**Track Q: 3D背景の先埋めの形はそのままでよい**",
        why_not_yet="**読んだ。器具はそのまま**",
    ),
    dict(
        path="inbox/note_q_census_3d_background_prefill_in_hearing_tables_20261117.md",
        what="**Track Q: これから作る層の聞き取りの表で、3D背景の初期値を名前と祖先で先に埋める(黒消しと同じ形)**",
        why_not_yet="**受けた。手順を器具にした**(当たる層 174、黒消しとの重なり 0)。次に作る表から入れる",
    ),
    dict(
        path="inbox/deliver_q7_trial20_page_images_20261117.md",
        what="**抽出ツール: Q7 の20行の頁の画と点検の表2本 / 恒久除外の門にポートフォリオの8頁を足した。前の便に入った画をどうするかの問い**",
        why_not_yet="**sha256 を確かめ(22/22)、画を開かずに Q へ写した**。前の便の画は消さないと抽出側に返した(裁定は母集団と候補の便の範囲。過去の便は撤回しない)",
    ),
    dict(
        path="inbox/note_census_order_85_shiryou_folder_sketch_images_20261117.md",
        what="**Track E: 形の裁定で落とす側に移った85層の裁定の画面のため、68層(代表の頁)の3枚組の発注の頼み(作者の求め)**",
        why_not_yet="**引き直して(68層とも85層の中・代表・恒久除外 0・祖先が非表示、残り17層は代表の側の同じ番号の層で覆われる)抽出側へ発注した**。画の納品待ち",
    ),
    dict(
        path="inbox/note_q_census_q7_trial20_page_images_order_20261117.md",
        what="**Track Q: Q7 の20行の頁の画の発注(ユーザーの承認あり)**",
        why_not_yet="**引き直して(Q5 の pos と一致・代表・恒久除外 0・見える層・Q5 の20行と重ならない)抽出側へ発注した**。画の納品待ち",
    ),
    dict(
        path="inbox/note_q_census_portfolio_exclusion_and_q5_result_20261117.md",
        what="**Track Q: ポートフォリオの頁を頁ごと除外したい(ユーザーの言葉)/ Q5 の結果(CLIP は名前に勝てない)**",
        why_not_yet="**ポートフォリオの頁を数えた(1つの作品単位に8頁・148層、同じバイトの写しは外に無い、名前・道の語で外に当たる頁は無い)**。**作者の答え「恒久除外の名簿に8頁を入れる」で名簿に入れた**(1 → 9頁)。a v7 の母集団は 437,425 → 437,277(前後とも 0.4921)、Q5 は 978 → 945。全 track に通達",
    ),
    dict(
        path="inbox/note_census_q_r_check50c_bar_read_name_rule_stands_20261117.md",
        what="**Track E: (ウ) の棒を読んだ —— 資料でない答え 0/50、名前の規則は据え置き(a は 215,247 = 0.4921 のまま)**",
        why_not_yet="**読んだ。a の版は作り直さない**(据え置き)。画素が0の4行と「分からない」4行の一致は抽出側に伝えた",
    ),
    dict(
        path="inbox/deliver_q5_trial20_page_images_20261117.md",
        what="**抽出ツール: Q5 の20行の頁の画(CanvasPreview に問う層の赤い枠)と点検の表2本**",
        why_not_yet="**sha256 を確かめ(22/22)、表が Q の一覧と20行同じ並びと確かめ、画を開かずに Q へ写した**",
    ),
    dict(
        path="inbox/note_q_census_q5_trial20_page_images_order_20261117.md",
        what="**Track Q: Q5 の20行の頁の画の発注(ユーザーの承認あり)**",
        why_not_yet="**引き直して(Q5 の pos と一致・代表・恒久除外 0・見える層)抽出側へ発注した**。画の納品待ち",
    ),
    dict(
        path="inbox/note_census_q_r_check50c_bar_number_corrected_20261117.md",
        what="**Track E: (ウ) の発注を受けた / 撤回のときの数の札を 215,961 → 211,605 に訂正(決め方は動かさない)**",
        why_not_yet="**読んだ**。撤回になったら a の判定の版で前後を両方印字する",
    ),
    dict(
        path="inbox/deliver_shiryou_name_check50c_images_20261117.md",
        what="**抽出ツール: 検定の50層(ウ)の3枚組 150枚と点検の表2本**(非表示の層を原寸の合成に描いた。画素が0の層 4)",
        why_not_yet="**sha256 を確かめ(152/152)、表が発注書と50行同じ並びと確かめ、画を開かずに E へ写した**",
    ),
    dict(
        path="inbox/note_census_check50c_v4_fixpoint_with_representative_column_20261117.md",
        what="**Track E: 検定の50層(ウ)の v4(鍵 v3 の代表の列で不動点まで置き換え)**",
        why_not_yet="**引き直して50行とも代表の頁。抽出側へ3枚組を発注した**(非表示でも原寸の合成ではその層を描いて枠)。画の納品待ち",
    ),
    dict(
        path="inbox/reply_q_kuro_keshi_prefill_form_differs_from_ours_20261117.md",
        what="**Track E → Q の写し: 黒消しの先埋めは欄を開ける census の形でよい。残した割合と見張りの割合を並べて印字してほしい**",
        why_not_yet="**読んだ。器具は変えない**(2つの割合は Q に回す記録の列から引ける。E への返事に書いた)",
    ),
    dict(
        path="inbox/note_census_check50c_v3_and_ask_for_representative_column_20261117.md",
        what="**Track E: 検定の50層(ウ)の v3(1層を置き換え)/ 鍵に代表の列を足す頼み**",
        why_not_yet="**v3 も置き換えた1層が代表でない頁だった。鍵 v3 に代表の列を足して送った**(代表でない 502 / 4,356)。E の v4 を待つ",
    ),
    dict(
        path="inbox/note_census_check50c_replaced_nonrep_four_plus_one_20261117.md",
        what="**Track E: 検定の50層(ウ)の置き換えた一覧 v2**(代表でない4層と、上限の連鎖で1層、計5層を入れ替え)",
        why_not_yet="**引き直すと、置き換えで入った pos 20 が代表でない頁の層だった**。E に v3 を頼んだ。発注はまだ",
    ),
    dict(
        path="inbox/deliver_q5_layer_images_20261117.md",
        what="**抽出ツール: Q5 の取り込んだ画像の層 978層の層だけの画と表・鍵**(描けなかった 0、画素が0の層 1)",
        why_not_yet="**sha256 を確かめ(980/980)、鍵が発注書と978行同じ並びと確かめ、画を開かずに Q へ写した**",
    ),
    dict(
        path="inbox/reply_q_census_q5_population_ack_and_prefill_sentinel_20261117.md",
        what="**Track Q: Q5 の一覧を受けた(.lip 446 は外し、母集団は .clip 978)/ 先埋めの見張りは census の決めでよい**",
        why_not_yet="**読んだ。器具はそのまま**。Q5 の画は抽出側が描いている途中(届いたら Q へ写す)",
    ),
    dict(
        path="inbox/note_q_census_kuro_keshi_prefill_in_hearing_tables_20261117.md",
        what="**Track Q: これから作る層の聞き取りの表で、黒消しの初期値を名前で先に埋める(欄は閉じない・見張りの行あり)**",
        why_not_yet="**受けた。手順を器具にした**(規則に当たる層 2,726)。次に作る表から入れる。最後の区切りの見張りの解釈を Q に確かめている",
    ),
    dict(
        path="inbox/note_q_census_q5_population_and_layer_images_order_20261116.md",
        what="**Track Q: 3D背景 Q5 の母集団の一覧と、全層の層だけの画の発注(ユーザーの承認あり)**",
        why_not_yet="**一覧を返し(1,424層、.clip 978 / .lip 446)、.clip 978層を抽出側に発注した**。画は納品待ち",
    ),
    dict(
        path="inbox/note_census_ruling_shiryou_folder_sketch_is_shiryou_20261116.md",
        what="**Track E: 作者の裁定 —— 資料のフォルダーに入った下絵は資料。当て順を変えて v7 を頼む**",
        why_not_yet="**a の判定 v7 を作って返した**(215,162 → 215,247、E と一致)。裁定の表に1行。鍵 v2 に祖先の資料の印を足した",
    ),
    dict(
        path="inbox/note_census_name_rule_validated_on_50_labels_and_wu_list_20261117.md",
        what="**Track E: 名前の規則を手元のラベルで検定(12/13)/ 検定の50層の一覧(ウ)の発注の頼み**",
        why_not_yet="**代表でない頁の層4つを返した**。置き換えた一覧を待って抽出側へ発注する(ユーザーの承認あり)",
    ),
    dict(
        path="inbox/note_q_census_q4_route_image_material_images_20261116.md",
        what="**Track Q: 取り込んだ画像の層100層の層の画と、層・祖先の名前を回す頼み(3D背景を色の画像で分類できるかの試し。新しい発注ではない)**",
        why_not_yet="**層の画100枚(sha256 一致)と名前の表を Q へ写した**。壊れた第1版と頁の画は写していない",
    ),
    dict(
        path="inbox/note_census_validation_approved_need_key_of_3557_20261116.md",
        what="**Track E: ユーザーの承認(検定の50枚・『下絵』のボタン)。3,557層の鍵の頼み**",
        why_not_yet="**4,356層の一群の鍵を返した**(層の名前なし)。一覧は E が引く。届いたら代表を引き直して発注",
    ),
    dict(
        path="inbox/note_census_hidden_reason_redecided_and_name_clause_20261116.md",
        what="**Track E: 『見えない』を落とす理由から外し、名前か祖先の『資料』で落とす(3,557 / 戻す 799)。一群の列の頼み2件**",
        why_not_yet="**a の判定 v6 を作って返した**(215,961 → 215,162、E と一致)。当て順で85層が動くことを返した",
    ),
    dict(
        path="inbox/note_census_q_r_rulings_rough_to_r_and_cutout_mark_20261116.md",
        what="**Track E: 作者の裁定 —— ラフ・下絵は絵で R へ / 切り出し・コラージュは落としたい対象、いまは印だけ**",
        why_not_yet="**裁定の表に1行足した**",
    ),
    dict(
        path="inbox/note_q_r_second50_labels_3d_ten_more_and_cutouts_20261116.md",
        what="**Track E → Q・R(写し): 第2弾のラベル —— 3D背景10層・切り出し14層**",
        why_not_yet="**写しとして受けた**。答えの表は census から Q へ配り済み",
    ),
    dict(
        path="inbox/note_census_second50_bar_read_rules_withdrawn_and_new_buttons_20261116.md",
        what="**Track E: 第2弾の50枚の棒を読んだ(絵の一部 15/50、群の中身は判定保留)。理由『出力に画素が0』『測れない』を撤回。次の便からボタン2つ**",
        why_not_yet="**a の判定 v4・v5 を作って E に返した**(216,303 → 216,301 → 215,961、E と一致)。答えの表を Q へ配った。『見えない』へ広げるかはユーザーに聞く",
    ),
    dict(
        path="inbox/deliver_q3_trial17_images_20261116.md",
        what="**抽出ツール: 黒消し v3 の17行の画(34枚)と表4本**(ユーザーの直接の指示で先行)",
        why_not_yet="**sha256 を確かめ、画を開かずに Q へ写した**。抽出側の対応表は census の鍵と17行一致",
    ),
    dict(
        path="inbox/note_q_census_q3_trial17_run_started_by_user_20261116.md",
        what="**Track Q: 抽出側の先行走行はユーザーの指示だった**",
        why_not_yet="**受けた**。納品書の記載と食い違わない",
    ),
    dict(
        path="inbox/deliver_image_material_check50b_images_20261116.md",
        what="**抽出ツール: 画像素材の二択の第2弾の画(50行 × 3枚)と点検の表**",
        why_not_yet="**sha256 を確かめ、画を開かずに E へ写した**。描き直すと『出力に画素が0』の群の 38/39 に画素がある(抽出側の言明)。棒は E が読む",
    ),
    dict(
        path="inbox/note_q_census_q3_trial17_approved_20261116.md",
        what="**Track Q: 黒消し v3 の17行の聞き取り(ユーザーの承認「1外す　2OK」)。表と画の発注の頼み**",
        why_not_yet="**鍵と見せる表を作った**(`hearing_q3_trial17.py`)。抽出側は census の便より先に同じ並びで描き始めていた(17行一致)ので追認の便を送った。画は納品されて Q に写した。**聞き取りは済んだ**(Q の要約 11-17: 17行のうち答えが残ったのは15行。Q は黒消しを区切った)。前の版の「画の納品待ち」は古い待ちのまま残っていた",
    ),
    dict(
        path="inbox/note_census_second50_ordered_received_and_sibling_negative_20261116.md",
        what="**Track E: 第2弾の発注・v4 の数・ラベルの配布を受け取った / 3D層の隣の列は取りこぼし 7/7**",
        why_not_yet="**受けた**。v4(種別 3d の2層を保留)は a の次の版で当てる",
    ),
    dict(
        path="inbox/note_q_3d_sibling_column_is_a_dead_end_20261116.md",
        what="**Track E → Q(写し): 3D層の隣の列は作者のカラー3D背景を見つけない**",
        why_not_yet="**写しとして受けた**",
    ),
    dict(
        path="inbox/deliver_census_q3_fresh_controls_columns_20261116.md",
        what="**抽出ツール: 黒消しの規則 v3 の新しい対照107層の列(便1 の層の列と Q2 の成分の列、4本)**",
        why_not_yet="**sha256 を4本とも確かめて Q へ回した**。census は点数を見ない(採点は Q と基盤)。K′ の12層は描画できなかった(抽出側の言明)",
    ),
    dict(
        path="inbox/note_census_second50_replaced_and_3d_held_out_of_empty_20261115.md",
        what="**Track E: 置き換えた第2弾の50層の一覧 / 種別 3d の2層を空の条項の保留へ(次の版)/ 3D層と同じ親の29層の理由の問い / 作者のラベルを Q へ配る頼み**",
        why_not_yet="**50行とも代表の頁と確かめて抽出側へ画を発注した**(ユーザーの承認あり)。29層の内訳を返し、答えの表(第2版だけ)を Q へ配った。保留の2層は a の次の版で当てる",
    ),
    dict(
        path="inbox/note_q_3d_background_handover_labels_and_blind_columns_20261115.md",
        what="**Track E → Q(写し): 3D背景の持ち分を Q へ渡す。ラベル50件・当たらなかった印・画素の列が効かない所**",
        why_not_yet="**写しとして受けた**。答えの表は census から Q へ配った",
    ),
    dict(
        path="inbox/note_census_second50_list_and_v3_crosschecked_20261115.md",
        what="**Track E: 画像素材の二択の第2弾の50層の一覧(見えている残りの340層から)/ v3 を独立に突き合わせて一致**",
        why_not_yet="**代表でない頁の層 3つを返した**。E が置き換えた一覧を待って抽出側へ発注する(ユーザーの承認あり)",
    ),
    dict(
        path="inbox/note_census_q_r_3d_background_not_deterministic_20261115.md",
        what="**Track E: 作者の裁定 —— カラーの3D背景はモノクロの3D背景と同じ扱いで、決定論では判定できない / a が3Dの層を落としていないかの問い**",
        why_not_yet="**裁定の表に載せ、返した**: 種別 3d の層は名前・種別・列の規則に当たっていない(空の条項で2層、どちらも表示されていない)",
    ),
    dict(
        path="inbox/note_census_check50_answered_rule_withdrawn_3d_background_20261115.md",
        what="**Track E: 画像素材の50枚の二択に作者の答え(資料 42 / 絵の一部 8)。棒どおり『出力に画素あり』の理由を外す。絵の一部の7層はカラーの3D背景。問い2件**",
        why_not_yet="**a の判定 v3 を作って E に返した**(E の数と一致)。作者の言明を裁定の表に足した。3D の印は構造の記録に無いと答えた。第2弾はユーザーの承認を取り、E の一覧を待つ",
    ),
    dict(
        path="inbox/note_census_check50_v2_screen_up_and_no_recount_20261115.md",
        what="**Track E: 描き直した画で第2版の画面を立てた / 画素の数え直しの発注は要らないと判じた**",
        why_not_yet="**受け取った**",
    ),
    dict(
        path="inbox/deliver_image_material_check50_images_redo_20261115.md",
        what="**抽出側: 画像素材の50枚を元の画像から描き直した(50行 × 3枚)。前の画は描画用のミップマップの古い切れ端だった**",
        why_not_yet="**census は画を開かずに E へ写した**(sha256 152本一致)。**全頁の画素の表も同じ切れ端を数えていた**ので、画像素材の層の画素の列に但し書きを足した(T129 の延長)。数え直しは新しい発注になるので出していない",
    ),
    dict(
        path="inbox/reply_q_census_q3_list_fixed_order_20261115.md",
        what="**Track Q: 新しい対照の一覧を107行のまま固定(ベタは7のまま)。抽出側への発注の頼み**",
        why_not_yet="**抽出側へ発注した**(層の列と Q2 の成分の列、器具の版は変えない)。届いたら Q へ回す",
    ),
    dict(
        path="inbox/note_q_census_q3_fresh_controls_20261115.md",
        what="**Track Q: 黒消しの規則 v3 のための新しい対照(コマ枠・髪や服のベタ・用紙、各約50)の一覧と、その画素の列の頼み(ユーザーの承認)**",
        why_not_yet="**一覧を引いて Q に返した**(コマ枠 50・用紙 50・ベタは 7 しか引けない)。抽出側への発注は Q が一覧を固定してから",
    ),
    dict(
        path="inbox/note_census_check50_images_broken_redo_order_20261115.md",
        what="**Track E: 作者が画像素材の二択を11問で止めた(画が壊れている)。抽出側への直しの発注4件**",
        why_not_yet="**ユーザーの承認を取って抽出側へ発注した**(一覧の50行は変えない)。50行の中にバイトが同じファイルの頁の組が2つあることを E に返した",
    ),
    dict(
        path="inbox/note_census_check50_screen_built_and_v2_crosschecked_20261115.md",
        what="**Track E: 二択の画面を立てた / a の判定 v2 を独立に突き合わせて全行一致 / .lip の層は 801 が正しい**",
        why_not_yet="**受け取った**(census の表は変えていない)",
    ),
    dict(
        path="inbox/reply_q_census_q2_run825_read_c1_fails_20261115.md",
        what="**Track Q: 825層の列を読んだ。輪郭の規則は対照で発火しすぎて使えない。新しい発注は無い / 対照の層に頁の写しが入っている**",
        why_not_yet="**返した**: 回送の sha256 の先頭の入れ違いは census の誤り(訂正を出した)。頁の写しはファイルの sha256 の束で数え直した表を出した",
    ),
    dict(
        path="inbox/deliver_image_material_check50_images_20261115.md",
        what="**抽出側: 画像素材の層の二択の画(50行 × 2枚、原寸の PNG 100枚)と点検の表2本**",
        why_not_yet="**census は画を開かない**(条例10)。sha256 101本一致、枠の点検 50/50、層が見える 50/50 を表で確かめて E の受信箱へ写した。"
                    "画面は E が作る。**画像素材の元の画像は合成にも層の画にも描かれていない**(抽出側の言明)",
    ),
    dict(
        path="inbox/deliver_census_q2_bar_columns_825_20261115.md",
        what="**抽出側: 黒消しの規則 v2 の列 —— 825層の骨格と輪郭の列(層の表・成分の表)**",
        why_not_yet="**表2本を Q へ回した**(sha256 一致)。採点と規則は Q と基盤のもの。census は採点しない",
    ),
    dict(
        path="inbox/deliver_census_koma_zlib_rebuild_20261102.md",
        what="**コマ枠の全表 `koma_frames_v2_zlib`**(7,658枠。取り違えがコマ枠のマスクに当たった"
             "113頁を作り直した。**IoU ≥ 0.99 が 6,528 → 6,551**)。**宛先は census**",
        why_not_yet="**この集計はコマ枠の表を公開表にしていない**(10-30 の版も未統合のまま)。"
                    "**sha256 3本一致。** **古い列は1行も動いていない**(先方の言明。引き直していない)",
    ),
    dict(
        path="inbox/deliver_b1_layer_colour_v2_20261102.md",
        what="**層の色の表 `layer_colour` の作り直し**(依頼3 72,839行 / ol29 / yearroot4。"
             "**動いた層 1,072**)。**先方は自分の構造 DB の `layer_colour` も置き換えた**",
        why_not_yet="**こちらの構造 DB は 10-26 17:57 の断面のままで、`layer_colour` は前の版** —— "
                    "**`mask_material.py` の `formats` はこの古い列を読む。** "
                    "**断面を取り直すかは、DB を丸ごと受け取るときに決める**(器具は読むだけ)。"
                    "**依頼3の層の種別の `_v2` だけは公開表に入れた**(`material_versions.csv`)",
    ),
    dict(
        path="inbox/push_h_i_affected_rows_20261102.md",
        what="**10-23 の調査の表3本と、器具の残っていない表15件の当たり**(抽出側 → 基盤・Track L)",
        why_not_yet="**この集計は3本のどれも読んでいない**(トーンの全数 / 柔らかい塗り / 塗り・トーンの棚卸し)。"
                    "**15件のうち census が読むのは `body_initcolor`・`grad_v1_v2_layer_map`・"
                    "調査中の候補の3件で、当たりは 0 / 0 / マスクの IoU 2枠(区分は変わらない)**",
    ),
    dict(
        path="inbox/push_h_fill_tone_inventory_affected_v2_20261102.md",
        what="**塗り・トーンの棚卸しの当たりの一覧 `_v2`**(10,435行。抽出側 → 基盤・Track L)",
        why_not_yet="**この集計は棚卸しの表を読まない**(先方も「census の表には効かない」と書いた)。"
                    "**sha256 2本一致**",
    ),
    dict(
        path="inbox/push_h_tone_layers_full_affected_v2_20261103.md",
        what="**トーンの全数の当たりの一覧 `_v2`**(414行 + 増えた 377行。抽出側 → 基盤・Track L)",
        why_not_yet="**この集計はトーンの全数の表を読まない。** **sha256 2本一致**",
    ),
    dict(
        path="inbox/push_sketch_set_author_answer_and_picks_20261103.md",
        what="**下絵の層のフォルダーについての作者の答えと、8月の対で下絵に選んだ層の一覧**(1,848対。"
             "`_v2` は目視の列を埋めたもの)。**宛先は census**",
        why_not_yet="**作者の答えは但し書きと `worksheet_folder_reach.csv` に取った。** "
                    "**対の一覧は抽出側の器具の選びの記録で、census の表の材料ではない**(対は作者の決定で作り直しを後回し)。"
                    "**目視は先方のもの**(下絵 97 / うち位置が合わない 3 / 資料 2。census は見ていない)。sha256 一致",
    ),
    dict(
        path="inbox/push_sketch_set_fill_occlusion_and_eye_check_20261103.md",
        what="**下絵の層のフォルダーの全面の塗りつぶし 243層が遮蔽の表で遮蔽物になっていた件**(抽出側 → 基盤)",
        why_not_yet="**遮蔽の採点は基盤の領分**で、この集計は被覆を1列も持っていない。sha256 一致",
    ),
    dict(
        path="inbox/push_occlusion_worksheet_rule_decided_20261103.md",
        what="**作者の決定: 作業用の層(下絵の層のフォルダーの中と、名前が `調整` の層)は遮蔽物にしない。"
             "半透明の主値は 10-27 の定義のまま、重みつきの被覆を別の列で足す**。遮蔽の表 `_v4` を測り直し中",
        why_not_yet="**遮蔽の採点は基盤の領分。** **census の遮蔽物の名前の表(`occluder_*`)は名前の規則で数えた類で、"
                    "`調整` を類の名前に持たない。** **ただし下絵の層のフォルダーの中の層が類に入っているかは数えていない**"
                    "(類は層名とフォルダーの鎖で引くので、中に入りうる。条例6)。sha256 一致",
    ),
    dict(
        path="inbox/deliver_soft_fill_layers_v2_20261102.md",
        what="**柔らかい塗りの表 `_v2`**(1,754 → 1,758行。**10-26 のマスクの初期値の直しの分も動いた**)",
        why_not_yet="**この集計は柔らかい塗りの表を読まない**(宛先は基盤・Track L)",
    ),
    dict(
        path="inbox/deliver_beta_ako6_ako7_v2_20261102.md",
        what="**ベタ2作品の `_v2`**(ベタが 14層増えた。**番号のずれた8枚が在る**)",
        why_not_yet="**宛先は基盤・Track L。** **納品の木に増えたフォルダー2つは "
                    "`delivery.UNDECLARED_KNOWN` に入れた**(番号がずれているので、名前で畳む表に入れない)",
    ),
    dict(
        path="inbox/deliver_m_colour_pilot2_four_pages_20261102.md",
        what="**Track M の採用4頁の層 170枚とマスク 21枚**(`colour_pilot2/`、`dataset_` が付かない)",
        why_not_yet="**宛先は Track M で、この集計はラスタを読まない**(条例10)。"
                    "**数だけ引き直した**: 層の数 40 / 50 / 77 / 45 は先方の既知セルと一致、"
                    "**マスクを持つ層 21 は、こちらが可視を問わず数えた `has_mask` と4頁とも一致**",
    ),
    dict(
        path="inbox/deliver_foundation_priority65_zlib_20261102.md",
        what="**優先65頁の成果物の作り直し**(層の一覧 151層 / 全層 PNG 2層 / トーン 7面 / コマ枠 6枠)",
        why_not_yet="**宛先は基盤・Track L。** **納品の木に増えたフォルダー3つは "
                    "`delivery.UNDECLARED_KNOWN` に入れた**",
    ),
    dict(
        path="inbox/note_p_census_columns_for_split_20261107.md",
        what="**Track P の依頼: 発注候補 941頁の作品の単位・カラーかモノクロか・作業途中の扱い**",
        why_not_yet="**答えた**: 器具 `p_split_columns.py`、頁ごとの全量は非公開(P と基盤へ)。"
                    "**作品の単位は作者の編の裁定と、ファイルの中身の共有で束ねた**(名前の似かたでは束ねない。編の境を跨ぐ共有は束ねない)。"
                    "**カラーかモノクロかの列は無い**(`colour_ratio_vs_author.csv` で作者の分類を再現しなかった)",
    ),
    dict(
        path="inbox/deliver_m_holdout8_20261107.md",
        what="**抽出側 → Track M の納品の写し**(8頁の層の画素とマスクのラスタ、`holdout8_20261107`)",
        why_not_yet="**ラスタは census が読まない**(条例10)。**census の材料表への外の既知セル**: "
                    "**形のあるマスク(葉)が census の材料の下限と8頁とも一致、層の数も census の行と8頁とも一致**(抽出側が別の器具で数えた)。"
                    "sha256 一覧(先頭 `63d5883d0514fc0b`)で 752本とも一致を census が確かめた。"
                    "**描画できなかった2層は構造 DB で `v_layer_kind = text`**(抽出側の推定を構造の側で確かめた)",
    ),
    dict(
        path="inbox/push_occlusion_edge_distance_request_20261107.md",
        what="**基盤 → 抽出側の依頼の写し**(覆われた線の画素の、遮蔽物の輪郭からの深さ)",
        why_not_yet="**宛先は抽出側、採点は基盤。** census の作業は無い",
    ),
    dict(
        path="inbox/reply_interview_ui_parts_20261107.md",
        what="**基盤の通達: 聞き取り UI の共通部品と指針**(と追補 `reply_interview_ui_parts_update_20261107.md`)",
        why_not_yet="**次に聞き取りの画面を作るときから使う。** いま作る画面は無い。返事は要らない",
    ),
    dict(
        path="inbox/deliver_p_order300_part1_20261109.md",
        what="**抽出側 → census・Track P の納品: 300頁の層の画素とマスク**(part1 = 8便 240頁、part2 `deliver_p_order300_part2_20261109.md` = 残り2便。着手の返信 `reply_p_order300_started_20261109.md`)",
        why_not_yet="**ラスタは census が読まない**(条例10)。抽出側の照合: 層は census の行と、材料は名簿と300頁とも一致、"
                    "書けなかったマスク3枚は census の面の表の `mask_unread` 3層と同じ層。"
                    "**未統合**: 300頁の層の行の画素の列(manifest の値)をまだ埋めていない",
    ),
    dict(
        path="inbox/deliver_stage_layer_pixels_20261109_v2.md",
        what="**抽出側の納品: 工程の段の候補 53,243層の画素の数**(初版 `deliver_stage_layer_pixels_20261109.md` は表のパスの誤記だけ違う。コマ枠のベクターで埋めた 505層 `deliver_stage_layer_pixels_koma_vector_20261110.md`)",
        why_not_yet="**統合した**: `layer_role_table.py` で1層1行の表に入れた(505層は印の列 `all_masks_from_koma_vector`)。sha256 は一覧と一致",
    ),
    dict(
        path="inbox/note_koma_mask_not_saved_20261110.md",
        what="**抽出側の知らせ: 新しい版の CSP がコマフォルダーのマスクなど作り直せるラスタを保存していない**(2022b〜2024c と 2017 の1頁)",
        why_not_yet="**census の面の表の `mask_unread` もこれと思われる(推定。抽出側)。** 段の表の 505層はコマ枠のベクターで埋めた値を使う。面の表・材料表の作り直しは頼んでいない",
    ),
    dict(
        path="inbox/note_census_role_predictor_column_order_20261109.md",
        what="**Track E の発注: 層の役割の予測器のための1層1行の表**(ユーザー決定: 予測器は E が持つ。基盤の申し送り `reply_judge_layer_role_assigned_20261109.md`)",
        why_not_yet="**答えた**: `layer_role_table.py`(53,243層・42列、非公開)。分け方の鍵は `split_units.py`(全作品フォルダー、P の単位と一致)",
    ),
    dict(
        path="inbox/note_census_hearing_round2_design_20261110.md",
        what="**Track E の発注: 次の聞き取りの便の設計**(便A 無作為・棒を読む唯一の便 / 便B 薄い段 / 便C 迷う層。ユーザー承認)",
        why_not_yet="**便A の頁を先に引いた**(`stage_hearing_round2_a.py`、seed 20261110、14項目・97層。画素の残り46層を抽出側に発注)。"
                    "**便B は E が仮説を決めてから**(引ける列を返事に書いた)。表はまだ作者に渡していない",
    ),
    dict(
        path="inbox/note_p_census_line_layer_name_misses_20261110.md",
        what="**Track P の共有: 層の名前 `線画` で線を引けなかった3頁**(返信不要)",
        why_not_yet="**層の役割の予測器(Track E)の材料。** census の作業は無い。3頁とも段の候補の表の外(名前で両方が当たる頁ではない)",
    ),
    dict(
        path="inbox/push_occlusion_edge_koma_mask_question_20261110.md",
        what="**基盤 → 抽出側の問い合わせの写し**(遮蔽の深さの表は読めないコマのマスクをどう扱ったか。第2段の切り出しの発注 `push_occlusion_edge_stage2_crops_20261109.md` の写しも)",
        why_not_yet="**宛先は抽出側、採点は基盤。** census の作業は無い",
    ),
    dict(
        path="inbox/note_census_request_drawing_stages_20261108.md",
        what="**Track E の発注: 工程の段(あたり / 下絵 / 清書)で同定した層**(先に、やるかを決める数3つ)",
        why_not_yet="**答えた: いまは「できない」。** 段を再現する列も作者の裁定も無い(作業用フォルダーで代えた前例は的中 2/129)。"
                    "名前の側の大きさだけ出した(線画系と下絵系の両方が在る頁 `.clip` 2,102 / `.lip` 730、的中率は測れない)。"
                    "**`.clip` の画素の3分けは段の同定が来てから。** 提案: 作者に段を付けてもらう標本(E とユーザーが決める)",
    ),
    dict(
        path="inbox/deliver_occlusion_edge_20261109.md",
        what="**抽出側 → 基盤の納品の写し**(遮蔽物の輪郭からの深さ、13,809層・2,000頁。IC1 全層一致)",
        why_not_yet="**宛先は基盤、採点も基盤。** census の作業は無い。本文の sha256 は一覧と一致(CSV は取っていない)",
    ),
    dict(
        path="inbox/note_n_census_process_pilot20_20261110.md",
        what="**Track N の依頼: 工程の聞き取りを20作の試しから**(2021〜2023b から10作 / 2024 系から10作、裁定済み11作を除く。ユーザー承認)",
        why_not_yet="**表を作った**: 器具 `process_hearing_pilot20.py`(seed 20261110、`.clip` の頁が在る作品、札の直下の頁は候補外)。"
                    "**11-10 に回収して `author_process.csv` に取った**(20行、値は書き換えない)。選択肢に「線画が無い」が無かった(11行がコメントで補った)",
    ),
    dict(
        path="inbox/reply_foundation_occ_edge_koma_mask_20261110.md",
        what="**抽出側 → 基盤の返事の写し**(遮蔽の深さの表は読めないコマのマスクを掛けない扱い。影響のありうる層 241頁・347層、鍵の CSV つき)",
        why_not_yet="**宛先は基盤。** census の作業は無い。本文と CSV の sha256 は一覧と一致",
    ),
    dict(
        path="inbox/deliver_colour_rounding_fix_20261110.md",
        what="**抽出側の追加便**(書き出しが丸めで飛ばした層 49 = P の300頁 45 + 他の便 4、と P の300頁の書けなかったマスク3枚をベクターで作った値)",
        why_not_yet="**P の300頁の分は重ねた**: `p_layer_rows.py` → `p_order300_page_layers_20261110_v2.csv`(`pixel_source` / `mask_source` に印)。"
                    "**他の便の4層は M の判断**(holdout8・pilot。census の表に画素の列は無い)",
    ),
    dict(
        path="inbox/note_fill_region_exclude_lettering_20261110.md",
        what="**fill-region の発注: 「絵から除外」する層の列**(描き文字 / 黒消し / エフェクト / 絵。作者「国勢調査によって除外されるべき」「クレンジング」)",
        why_not_yet="**受けた。分担はユーザーの決定(11-10)**: 予測は Track E の層の役割の予測器に区分を足す。census は名前の当て方の列(推測)・"
                    "区分の聞き取りの表・的中と取りこぼし。**名前の列から始める。聞き取りは E の便の設計を待つ**",
    ),
    dict(
        path="inbox/push_occlusion_edge_stage2_cancel_20261110.md",
        what="**基盤 → 抽出側の取り消しの写し**(遮蔽の深さ 第2段の切り出し。作者「この実験に意味はない」)と追記(閉じたのは食い込みの検証だけ、遮蔽の調査は続く)",
        why_not_yet="**宛先は抽出側。** census の作業は無い(追記 `push_occlusion_edge_stage2_cancel_addendum_20261110.md` も同じ)",
    ),
    dict(
        path="inbox/deliver_stage_round2a_and_draw_colour_20261110.md",
        what="**抽出側の納品: 便A の残り 46層の画素と、段の候補 53,289層の描画色**(sha256 一覧と一致。描画色の意味は抽出側の推定: CSP のレイヤーカラー = 表示の置き換え)",
        why_not_yet="**層の役割の表に入れた**: `layer_role_table.py` → `layer_role_table_20261110_v2.csv`(53,289層、描画色4列)。"
                    "**既知セル: P の300頁の表(census が manifest から組んだ)と重なる 9,453層で3列とも一致**。ラベルの在る層で enable=1 は 0",
    ),
    dict(
        path="inbox/note_census_b_hypotheses_measured_20261110.md",
        what="**Track E の決定: 便B は名前を使わず 芯4頁 + 広4頁**(当て込みの閾値と札に書く)/ 重なり順の向きの問い / 「どちらも無い」頁の構造の列の見積りの問い",
        why_not_yet="**頁を引いた**(描画色2頁を足して10頁、`stage_hearing_round2_b.py`)。**550行で、8頁が1頁で20行を超える** —— 作者の大きさの規律と合わないので表は渡さず E とユーザーに返した。"
                    "向き: 位置1 = 手前(用紙 7,642層が全部、兄弟の中で最小の `order_in_parent`)",
    ),
    dict(
        path="inbox/note_census_exclude_axis_and_20row_split_20261110.md",
        what="**Track E: 除外は別の軸(2軸)/ 便A・便B を20行ずつに割る / 描画色はラベルの層に値が無く測れない**",
        why_not_yet="**便A を E の割り方で5束にした**(`stage_hearing_round2_a_sheets.py`。A-2 は1頁42行の例外。再掲2頁は 11-09 の並びと一致)。作者に渡すかはユーザー。"
                    "**回収: A-1 / A-2 / A-3(11-12、7行)/ A-4(11-12、18行)/ A-5(11-12、14行)= 便A 97行そろった。便B に機械の答えを先に入れる提案を E に出した**",
    ),
    dict(
        path="inbox/note_census_template_first_hold_hearing_20261110.md",
        what="**Track E: 順番を変える(ユーザーの指示)** —— 軸2 の聞き取りは保留、先にテンプレートの決定論的な除外。(a) 全層の層名の棚卸しの依頼",
        why_not_yet="**(a) を出した**: `layer_name_inventory.py` → `layer_name_inventory_20261110.csv`(非公開、層名 × 種別 16,479行)。(b) 画素の署名・黒消しの統計量は承認待ちで E が保留",
    ),
    dict(
        path="inbox/reply_e_sketch_contents_to_role_predictor_20261110.md",
        what="**基盤 → E の回送の写し**(下絵の層の中身の仕分けを役割の予測の枠へ。白い塗りがアルファで墨に数えられた件)",
        why_not_yet="**宛先は E。** census に効く点: **census の画素の数はアルファで数えている**(白で塗った画素も `n_px_a_gt0` に入る)。E に添えた",
    ),
    dict(
        path="inbox/note_census_a1_keep_choices_20261111.md",
        what="**Track E: 便A の選択肢は変えない(空は画素の列で決まる)/ A-2 を出す / 黒消しの別名の層名は材料のまま / 便B と軸2 に「空」の選択肢と機械の印**",
        why_not_yet="**A-2 をユーザーに送った**(添えた一言が A-1 と違うと E に記録)。答えの取り込みに「分からない∧空」の印字を足した。"
                    "**便B の印は 65/111層の画素が無く付けられない** —— 表は作らず、抽出側への一覧 `stage_layers_order_round2b_20261111.csv` を用意(発注はユーザーの承認待ち)",
    ),
    dict(
        path="inbox/note_fill_region_exclusion_impact_20261111.md",
        what="**fill-region: テンプレートと黒消しの別名の層は fill-region の単位に当たらない。当たるのは黒消し(別の名前の道)と描き文字・エフェクト**",
        why_not_yet="**census の作業なし。** 作者が黒消しと答えた単位は別の名前の道にある —— 別名の候補として作者に聞く項目に残す",
    ),
    dict(
        path="inbox/note_census_chousei_confirmed_20261112.md",
        what="**Track E: 作者がテンプレートと答えた塗りの層の名前を、ユーザーの承認で除外の表の「確定」にした**(落ちる層 52,009 → 54,392)",
        why_not_yet="**受けた。** 除外の表の正本は E。census が a の層の一覧を作るときは、この行を入れる",
    ),
    dict(
        path="inbox/note_census_3d_line_kind_author_20261113.md",
        what="**R: 3D 出力の線画を別の種別にしたい(作者)。既存の記録で印の列が作れるかの頼み(発注は止める)**",
        why_not_yet="**一次の見立てを返した**: 構造 DB の列では見分けが付かない。画素の形式5 は名前とよく重なるが、作者の答えの付いた行に値が無い。全頁の画素の発注に形式の列を足す案を R に返した。**ユーザーの承認(11-13「OK　足して」)で抽出側に追補を出した**",
    ),
    dict(
        path="inbox/deliver_full_clip_pixels_batch01_20261113.md",
        what="**抽出側: 全 .clip 頁の層の画素、便1(20頁・988層。形式の列と層自身のマスクの列つき)**",
        why_not_yet="**取り込んだ**(`full_clip_pixels_intake.py`: sha256 一致、頁と層の数が発注と一致、役割の表 v3 と重なる104層で空の印が全部一致)。残り15便は未着",
    ),
    dict(
        path="inbox/deliver_full_clip_pixels_batch02_20261113.md",
        what="**抽出側: 全 .clip 頁の層の画素、便2(364頁・43,099層)。頁のエラー1頁(古い版の頁)は直した道具で流し直した差し替えが別に届いた**",
        why_not_yet="**取り込んだ**(差し替えの前と後を印字。頁のエラー 1 → 0。役割の表 v3 と重なる層で空の印は全部一致)。画像素材の層は列で外せるようにした",
    ),
    dict(
        path="inbox/deliver_full_clip_pixels_batch03_20261113.md",
        what="**抽出側: 全 .clip 頁の層の画素、便3〜便7(届いた順に便4・5・3・6・7、計 2,515頁・197,800層)**",
        why_not_yet="**取り込んだ**(5便とも sha256・頁・層の数が一致、頁のエラー 0。役割の表 v3 と重なる層で空の印は全部一致。画像素材の層の数は抽出側の数と一致)",
    ),
    dict(
        path="inbox/note_full_clip_pixels_all_batches_20261113_v3.md",
        what="**抽出側: 全 .clip 頁の層の画素、16便すべて(7,662頁・312,762層)。便8〜便16 を含む。最初の2版の知らせは抽出側の誤りで、第3版が正**",
        why_not_yet="**取り込んだ**(16便とも sha256・頁・層の数が一致、頁のエラーは差し替えの1頁だけ。役割の表 v3 と重なる 53,354層で空の印は規則の値どうしで全部一致)。まとめた表を E と R に出した",
    ),
    dict(
        path="inbox/note_full_clip_pixels_noref_layers_20261113.md",
        what="**抽出側: 「画素の参照が無い」層は空ではない(新しい版の保存形式が描画の塊を保存しない層。文字・塗り・トーン・画像素材など)**",
        why_not_yet="**取り込みでは描画できなかった層の空の印を空欄(測れない)にしている**ので、空として落ちない。E と R に念を押した",
    ),
    dict(
        path="inbox/consult_census_q2_bar_columns_ic1b_20261113.md",
        what="**抽出側: 黒消しの規則 v2 の合成図形 IC1b —— 浅い X だけ期待から外れた。原稿は流していない**",
        why_not_yet="**Q に回り、Q が案 C と新しい図形を決め、さらに輪郭の列を足した**(どちらもユーザーの承認)。census が2通を抽出側へ回送した",
    ),
    dict(
        path="inbox/reply_q_census_q2_ic1b_choose_c_ic1c_20261113.md",
        what="**除外の track: 浅い交わりは案 C で。IC1b の出し直しと新しい図形 IC1c**",
        why_not_yet="**抽出側へ回送した**(本文は逐語)",
    ),
    dict(
        path="inbox/reply_q_census_q2_add_contour_columns_20261113.md",
        what="**除外の track: 黒消しの主の判定を輪郭の列から取る(ユーザーの問いから)。合成図形 IC-R。原稿の層は1回だけ流す**",
        why_not_yet="**抽出側へ回送した**(本文は逐語)",
    ),
    dict(
        path="inbox/deliver_clip_pairs_v6_20261114.md",
        what="**抽出側 → 基盤: 線画・下絵の対 v6(census の名簿 v2 の落とす頁を外した 1,742頁)。census は写し**",
        why_not_yet="**census の作業なし。** 外した頁の数は名簿 v2 の「落とす」の数と一致することだけ確かめた",
    ),
    dict(
        path="inbox/note_census_ask_merged_pixels_7bins_and_holdouts_20261114.md",
        what="**Track E: 全頁の画素の途中の表を欲しい(器具の点検用)/ 最後の数は16便そろってから読むと先に宣言**",
        why_not_yet="**16便そろった版を出したので、途中の版は出していない**",
    ),
    dict(
        path="inbox/note_census_empty_clause_final_read_20261114.md",
        what="**Track E: 全16便で空の条項を当てた最後の読み / 『除外しない』の層にも当たった行を書いてほしい / 層ごとの判定は census が作り直して配るのが筋**",
        why_not_yet="**census が同じ規則で作り直した**(`a_verdict_v2.py`)。E の層ごとの判定と全行で状態・理由とも一致。『除外しない』の層に当たった行を書いた。R・Q に配った",
    ),
    dict(
        path="inbox/note_census_q_unrasterized_image_material_20261114.md",
        what="**Track E: 作者が境目を決めた(ラスタライズされていない取り込み画像は a、された後は Q)。属性の確認4件**",
        why_not_yet="**構造の記録で答えた**(`image_material_structure.py`): 印は生のブロックの鍵と全層で重なる / 素材の小分けは使えない / ラスタライズの後の跡は記録では言えない",
    ),
    dict(
        path="inbox/note_census_image_material_confirmed_and_ancestors_order_20261114.md",
        what="**Track E: 画像素材を確定にした(作者の指示)。見えている層の祖先の列と、.lip の層の表示の印がほしい**",
        why_not_yet="**表を作って E に出した**(構造 DB だけ)",
    ),
    dict(
        path="inbox/note_census_image_material_three_states_20261114.md",
        what="**Track E: 作者の指摘で画像素材を3つに分け直した。層自身の位置と大きさは記録にあるか**",
        why_not_yet="**オフセットは在るが、画像の大きさは記録に無い**(生のブロックが解かれていない)。読むなら新しい発注になるので止めた",
    ),
    dict(
        path="inbox/note_census_order_image_material_50_check_20261114.md",
        what="**Track E: 画像素材の50枚の二択の画の発注(ユーザーの承認)**",
        why_not_yet="**抽出側へ発注した**(50層 × 2枚)。census は画を開かないので、画面は E に作ってもらう",
    ),
    dict(
        path="inbox/reply_census_q2_ic1b_ic1c_icr_20261114.md",
        what="**抽出側: 黒消しの規則 v2 の合成図形 —— IC1b の出し直し・IC1c・IC-R とも期待のある図形は全部通った。次は原稿の層**",
        why_not_yet="**表3本を Q へ回した**(本文は抽出側から Q に写し済み)。手順の直し2点は Q が判じる",
    ),
    dict(
        path="inbox/note_census_empty_clause_authors_ruling_20261113.md",
        what="**Track E: 作者の裁定 —— 名前の答えが『除外しない』の3つの層名も、空のときだけは落ちる。E の表に空の条項を確定で入れた**",
        why_not_yet="**裁定の表に載せた**(層名は公開物に書かない)。空の印を全層で作るのは全頁の画素が揃ってから",
    ),
    dict(
        path="inbox/note_census_a_verdict_crosschecked_and_empty_rule_20261113.md",
        what="**Track E: 層ごとの a の判定が E の篩と一致 / .lip の層の空の印はあるかの問い / 判定の表の写しを R へ**",
        why_not_yet="**返した**: .lip の層の空を言える印は構造の記録に無い(画素の表に .lip の層は0、画素の参照の印は全層で真)。判定の表の写しを R に出した",
    ),
    dict(
        path="inbox/reply_census_3d_rows_list_20261113.md",
        what="**R: 作者の答えの付いた3D の線画の10行の一覧**",
        why_not_yet="**全頁の画素で該当の層が届いてから**、名前の側と形式の側の的中率を出す(便1 では0行)",
    ),
    dict(
        path="inbox/reply_q_census_q2_synthetic_decisions_20261113.md",
        what="**除外の track: 黒消しの規則 v2 の列の定義を3点決めた(ユーザーの承認)、新しい合成図形で器具をもう一度確かめる**",
        why_not_yet="**抽出側へ回送した**(本文は逐語)。原稿の層は合成図形が通ってから",
    ),
    dict(
        path="inbox/note_census_mayer_same_work_question_20261112.md",
        what="**R の問い: 札の違う同じ名前の作品フォルダーの組は同じ作品か(便A と便B の間の1組)**",
        why_not_yet="**census の記録では別の単位**(中身の共有も編の裁定も無い)。名前で同定しないので、ユーザー(作者)に聞いた。"
                    "**作者の答え(11-12): 札 c の方が完成形、ほか2つは除外** → 版の裁定の表に `Vc` で載せ、R に知らせた",
    ),
    dict(
        path="inbox/note_census_round2b_v4_approved_20261112.md",
        what="**R: 便B v4(B-3〜B-7)を作者に渡すことにユーザーの承認**",
        why_not_yet="**B-3 をユーザーに渡し、取り込んで R に返した。B-4 を渡した**(1回1束)",
    ),
    dict(
        path="inbox/note_e_census_q_track_r_greeting_20261112.md",
        what="**R の挨拶: 工程の段を持つ / 登録を文のまま写した / 便B の選択肢を確かめた / 層ごとの a の判定の写しがほしい**",
        why_not_yet="**写しを渡した。** 承認は R が取るとあったが、census は先にユーザーの承認を受けて B-1・B-2 を出していた(R に書いた)",
    ),
    dict(
        path="inbox/note_census_round2b_drop_template_choice_20261112.md",
        what="**R: 便B の選択肢から「テンプレート」を外す(ユーザーの決定)**",
        why_not_yet="**B-3〜B-7 を作り直した**(v4)。B-1・B-2 は読む前に旧い選択肢で出て、答え済み",
    ),
    dict(
        path="inbox/note_census_round2b_choices_gray_beta_shadow_20261112.md",
        what="**R: 便B の選択肢にグレー彩色・ベタ・陰影を足す(ユーザーの決定)**",
        why_not_yet="**v4 に入れた**(前便と1回にまとめた)。作者に渡すのは R が承認を取ってから",
    ),
    dict(
        path="inbox/note_dark34_author_answers_20261112.md",
        what="**Track D: v5 で黒い面の目安が立つ34頁の作者の答え(混ざっていない 20 / 別の絵 9 / どれでもない 5)**",
        why_not_yet="**受けた。** 二重の頁の名簿 v2 を D の集計に当てるかは D と基盤の判断",
    ),
    dict(
        path="inbox/reply_track_r_opened_20261112.md",
        what="**基盤: 絵である層を当てる track(R)を立てた。工程の段の聞き取りの宛先を R に変える。便B は作者に渡す前にユーザーの承認**",
        why_not_yet="**宛先を変えた。** 便A の答え・便B の7束(v3)・層の役割の表 v3 を R に渡した。"
                    "**ユーザーの承認(11-12「おくって」)で便B を出した。** B-1 を取り込んで R に返した(`stage_hearing_round2_b_answers.py`)。B-2 を出した",
    ),
    dict(
        path="inbox/consult_census_q2_bar_columns_synthetic_20261112.md",
        what="**抽出側の相談: 黒消しの規則 v2 の列が、合成の図形で期待から2点外れた(端の欠けで IoU が届かない / 太い形で幅が出ない)。原稿の分は流していない**",
        why_not_yet="**除外の track へ回した**(sha256 一致)。列の定義は除外の track の登録の側なので census は選ばない",
    ),
    dict(
        path="inbox/push_clip_pairs_v6_order_20261112.md",
        what="**基盤 → 抽出側(写し): 対の v6 の発注(線画の層の選び方を2点直し、二重の頁の名簿 v2 で落とす頁を外す)**",
        why_not_yet="**受けた。** census の名簿 v2 が使われる。納品の写しが来たら受ける",
    ),
    dict(
        path="inbox/reply_foundation_clip_pairs_v6_smoke_20261112.md",
        what="**抽出側 → 基盤(写し): 対の v6 の試しの5頁**",
        why_not_yet="**受けた。** 3D の同定が要るかもしれないと書かれているが、頼みはまだ無い",
    ),
    dict(
        path="inbox/note_census_add_template_choice_20261112.md",
        what="**Track E: 段の選択肢に「テンプレート」を足す(ユーザーの指示)。まだなら A-3 を止める / 棒の読み方を先に固定**",
        why_not_yet="**census が見落とした**(03:36 着、通達確認の起点の取り方で拾えなかった)。A-3〜A-5 は旧い選択肢のまま出た。便B v3 で足した",
    ),
    dict(
        path="inbox/note_census_bin_a_bar_read_and_choice_missing_20261112.md",
        what="**Track E: 便A の棒を読んだ(多数派 0.3908 / 名前の当て方 0.7447・全母数 0.4023)/ 選択肢「テンプレート」が作者に届いていなかった**",
        why_not_yet="**見落としを認めて返した。** 便B v3 に選択肢を足した",
    ),
    dict(
        path="inbox/note_census_step3_bar_read_and_round2_in_table_20261112.md",
        what="**Track E: 第3段の棒は届かなかった(否定)/ 第2回の答えを除外の表に入れた / 便B の先入れに異議なし / 頼み4つ**",
        why_not_yet="**頼みに答えた**(重なり 0層、層ごとの a の判定の表、フォルダーの中身)。便B を v3 で作り直した(12行を機械で閉じ、作者は99行)",
    ),
    dict(
        path="inbox/note_census_a_open_items_and_missing_mask_column_20261112.md",
        what="**Track E: a の残りを数え切った / 画素の発注にマスクそのものの列が落ちていた**",
        why_not_yet="**全頁の発注に列を入れた。** 頁の数と .lip の層の数を返した",
    ),
    dict(
        path="inbox/note_census_authors_three_rulings_20261112.md",
        what="**Track E: 作者の裁定3件(属性で落ちる層 / 一部は Q の持ち分 / テンプレートのフォルダーは名前で落とせる)**",
        why_not_yet="**全頁で中身を数えた**(67頁では型だけだったフォルダーに、全頁では型以外の層が37)。属性の出どころを返した",
    ),
    dict(
        path="inbox/note_census_order_empty_pixels_corpus_and_two_rulings_20261112.md",
        what="**Track E: 全頁の画素の発注(ユーザーの承認)/ .lip の層と候補3行の材料 / 作者の裁定2件**",
        why_not_yet="**抽出側へ発注した**(`full_clip_pixels_order.py`: .clip 7,662頁・312,762層、年代札で16便)。.lip の層 124,663、うち .clip に同じ(名前, 種別)が無い層 53,865",
    ),
    dict(
        path="inbox/note_q_census_order_q2_bar_columns_20261112.md",
        what="**除外の track: 黒消しの規則 v2 の列の発注(ユーザーの承認)。便1 と同じ825層、合成の図形で器具を先に確かめる**",
        why_not_yet="**抽出側へ発注した**(一覧は便1 と同じ)",
    ),
    dict(
        path="inbox/note_q_census_author_kuro_keshi_standalone_20261112.md",
        what="**除外の track: 作者の答え(黒消しは独立した層で他と混ざらない)/ 同じ頁に2層以上の頁の数の頼み**",
        why_not_yet="**裁定の表に載せた。** 名前の側で数えて、2層以上の頁は 0",
    ),
    dict(
        path="inbox/note_q_all_q1_kuro_keshi_result_20261112.md",
        what="**除外の track: 黒消しの第1版の結果 —— 規則は名前に負けた。予測を列にしない**",
        why_not_yet="**受けた。** census の表には足さない",
    ),
    dict(
        path="inbox/reply_foundation_v5_sample_cleansing_20261112.md",
        what="**抽出側 → 基盤(写し): v5 の見本の誤り(親フォルダーの名前を見ていない / 下絵が複数の層)/ 二重の頁の名簿 v2 を受けた**",
        why_not_yet="**受けた。** 名簿 v2 の sha256 は一致と先方が確認。3D の同定は census の領分だが、この便での頼みは無い",
    ),
    dict(
        path="inbox/push_lineart_layer_selection_v5_sample_20261112.md",
        what="**基盤 → 抽出側(写し): 対の線画に選ばれた層が線画ではない頁 —— 選び方を直す依頼**",
        why_not_yet="**受けた。** 返し先は census。届いたら基盤・E・D に写す",
    ),
    dict(
        path="inbox/deliver_q1_trial17_images_20261112.md",
        what="**抽出側の納品: 除外の track の17行の画(34枚、原寸)と点検の表**。2行は問う層が非表示で、頁の合成に写らない",
        why_not_yet="**除外の track へ回送した**(sha256 36件一致。census は画を開いていない)。非表示の2行の扱いは除外の track が決める",
    ),
    dict(
        path="inbox/note_census_name_hearing_round2_approved_20261112.md",
        what="**Track E: 層名の聞き取り 第2回(20行)の発注。問いは「どの頁でも絵から除外してよいか」。1行目は名前ではなく効果の列で引く**(ユーザーの承認あり)",
        why_not_yet="**表を作った**(`name_hearing_round2_sheet.py`。下書きの数を棚卸しと構造 DB で引き直して全部一致、名前の行と1行目の重なり 0層)。"
                    "**答えを取り込んで E に返した**(`name_hearing_round2_answers.py`。よい 12 / だめ 7 / 分からない 1、第1回とは別のファイル)",
    ),
    dict(
        path="inbox/deliver_template_pages_step3_20261112.md",
        what="**抽出側の納品: 第3段の全67頁(4,248層)**。画像素材の画素0 は空ではない見込み(元の画像を読んでいない)",
        why_not_yet="**Track E へ回送した**(sha256 一致)。読みは E",
    ),
    dict(
        path="inbox/note_q_census_bin1_received_ic1_ok_20261112.md",
        what="**除外の track: 便1 を受けた(既知の3層は一致)/ 規則を追補で直した / 便1 の一覧に作品単位の列がほしい**",
        why_not_yet="**作品単位の列つきの一覧を渡した**(発注した一覧は変えない)",
    ),
    dict(
        path="inbox/note_q_census_q1_trial17_approved_20261112.md",
        what="**除外の track: 作者に見せる17行にユーザーの承認。表と画の発注**",
        why_not_yet="**並びの鍵と見せる表を作り(層の名前は出さない)、抽出側へ画を発注した**(17層 × 2枚、原寸)。画は census が開かずに回送する",
    ),
    dict(
        path="inbox/deliver_grey_stats_bin1_20261112.md",
        what="**抽出側の納品: 階調の統計の便1(825層の色の内訳と連結成分 5,301行)**。既知の3層の画素数は一致",
        why_not_yet="**除外の track へ回送した**(sha256 一致。既知の3層は層の役割の表 v3 でも一致)。読みは除外の track",
    ),
    dict(
        path="inbox/deliver_template_pages_step3_smoke_20261112.md",
        what="**抽出側の納品: 第3段の試しの1頁(99層)**。残りの頁は続けて流す",
        why_not_yet="**Track E へ回送した。** 塗りの層の数え方がトーンの便と違う(この便は全面の約束を使わない)と添えた",
    ),
    dict(
        path="inbox/note_census_a_taken_over_canvas_and_tone_verdict_20261112.md",
        what="**Track E: a を引き取った / 作者がテンプレートと答えた塗りの層の名前を除外の表に足す提案(ユーザーの承認待ち)/ 規則が届き得る単位の上限 / トーンは名前を使わず効果の列**",
        why_not_yet="**受けた。** 除外の表に足す件はユーザーに上げた",
    ),
    dict(
        path="inbox/reply_census_pairs_v5_arrived_20261112.md",
        what="**基盤: 対の v5 が届いた。二重の頁の一覧は v5 で作ってよい(QC で外す頁を先に落とす)**",
        why_not_yet="**一覧を作った**(`duplicate_pages_v5.py`: 114組・257頁)。フォルダーのつながりで8行に畳んだ聞き取りの表を作った(`hearing_duplicate_folders_v5.py`)。"
                    "**ユーザーの承認(11-12「よい」)で作者に渡した。** 答えから採る頁の名簿を作り、基盤・D・抽出側に返した"
                    "(`duplicate_folders_v5_answers.py`: 二重の組の頁のうち 採る 174 / 落とす 83)。"
                    "**v2: ユーザーの決定(11-12「フォルダごとはずしていい」)で、同じフォルダーの組の外の23頁も落とした(落とす 83 → 106)。v1 は残した**",
    ),
    dict(
        path="inbox/deliver_tone_mask_pixels_ako6_20261112.md",
        what="**抽出側の納品: 1作品フォルダーのトーンの層のマスクの画素(4,784 + 167層)と、トーンの設定の値**。塗りの層は全面を描いた約束の値で数えた",
        why_not_yet="**sha256 一致。census で数え直して、塗りの層のうち自分のマスクが 0 の層 2,865(E と一致)。** 表 v3 には入れていない(塗りの層はほぼ母集団の外)。"
                    "塗りの層を表に入れるときはマスクそのものの画素の列を足す",
    ),
    dict(
        path="inbox/note_census_tone_clause_measured_and_a2_read_20261112.md",
        what="**Track E: トーンの条項に母数が付いた(1作品フォルダーで 2,865層がマスクで全部消えている)/ 便A の束2 の読み(採点なし)**",
        why_not_yet="**受けた。** 聞き取りの項目にする提案は除外の track の持ち分なので写した",
    ),
    dict(
        path="inbox/note_census_round2b_marked_and_tone_name_verified_20261112.md",
        what="**Track E: 便B の空の印を手元でも付けた(6層)/ トーンの名前の形と効果の列の照合 / 全層の 2×2 の依頼**",
        why_not_yet="**2×2 を出した**(全層で 名前∧有効 89,059 / 名前∧無効 61 / 無効でない側の取りこぼし 2,001)。空の6層は census と一致",
    ),
    dict(
        path="inbox/note_census_step3_signature_and_canvas_ask_20261112.md",
        what="**Track E: 第3段(テンプレートの画素の署名)を手元の表で走らせた / キャンバスの大きさの依頼**",
        why_not_yet="**キャンバスの集計を出した**(`template_pages_step3_order.py`。.clip で 16種)",
    ),
    dict(
        path="inbox/note_census_step3_corpus_order_approved_20261112.md",
        what="**Track E: 第3段の頁の発注(1作品単位1頁・層を全部、先に1頁)。ユーザーの承認あり**",
        why_not_yet="**抽出側へ発注した**(67頁・4,248層。.lip だけの15単位は外した)。納品待ち",
    ),
    dict(
        path="inbox/note_census_step3_rule_addendum_20261112.md",
        what="**Track E: 第3段の読みの規則に条項を1つ足した(発注は変わらない)**",
        why_not_yet="**census の作業なし。** 発注の中身は変えていない",
    ),
    dict(
        path="inbox/reply_census_duplicate_pages_20261112.md",
        what="**基盤の回送: 対の中で二重に入っている頁のどれを使うかは census(ユーザーの決定)**。採る版を名簿の列にしてほしい",
        why_not_yet="**受けた。対の新しい版ができてから、その頁で一覧を作り直し、作者に20行の試しで聞く**(作者に渡す前にユーザーの承認)",
    ),
    dict(
        path="inbox/reply_p_census_colour_stage3_order_20261112.md",
        what="**Track P: カラーかの聞き取りの第3段は P の頁を持つフォルダーから(ユーザー了承)** / 11-09 の層の種別の依頼の催促",
        why_not_yet="**種別の列を渡した**(`p_layer_kind_300.py`、40,879行、引けない行 0)。第3段の表はまだ作っていない",
    ),
    dict(
        path="inbox/note_p_census_layer_kind_300_20261109.md",
        what="**Track P: 300頁の全層に層の種別の列を**",
        why_not_yet="**11-12 に渡した**(11-09 から census が取りこぼしていた)",
    ),
    dict(
        path="inbox/note_q_census_bin1_amendment_fixed_order_go_20261112.md",
        what="**Track Q: 便1 の一覧を登録の追補で固定。発注を出してよい**",
        why_not_yet="**抽出側へ発注した**(SCP、着弾を確認)。納品待ち",
    ),
    dict(
        path="inbox/deliver_stage_round2b_and_draw_colour_20261112.md",
        what="**抽出側の納品: 便B の残り 65層の画素と描画色**(sha256 一覧と一致。頁のエラー 0、描いた 63 / 画素0 2)",
        why_not_yet="**層の役割の表 v3 に入れた**(53,354層。v2 の 53,289層は全列そのまま。既知セル: 描画色が P の300頁の表と 9,453層で一致)。"
                    "末尾に作者の定義 C の空の列を足した。便B の7束の表を作った(作者には便A の後に出す)",
    ),
    dict(
        path="inbox/note_census_round2b_65_order_approved_20261111.md",
        what="**Track E: 便B の65層の発注にユーザーの承認(列は変えない)。便B は全部通常の層なので、トーンの条項は試せないと札に書く**",
        why_not_yet="**既に 11-11 12:23 に発注済み**(行き違い)。納品待ち。札の但し書きは受けた",
    ),
    dict(
        path="inbox/note_census_tone_order_approved_and_mask_fill_lead_20261111.md",
        what="**Track E: トーンの層は塗りの種別に居るらしい(名前の形から。推定)。1作品の塗りの層を全部、の発注にユーザーの承認**",
        why_not_yet="**同じ作品フォルダーで、トーンのフォルダーの外の塗りの層 167 を抽出側へ追加で発注した**(これで塗りの層 4,482 が全部)。"
                    "効果の値の出所と網の角度を抽出側に聞いた",
    ),
    dict(
        path="inbox/note_census_empty_definition_fixed_20261111.md",
        what="**Track E: 「完全に空」は作者が決めた —— 自分のマスクだけ見る(C)+ 画素は在るが自分のマスクで全部消えている層も空(トーンの形)**。空を段の選択肢にしない",
        why_not_yet="**受けた。** 便B の機械の印を C にし、段の選択肢から空を外した(行と頁は不変)。段の候補の表で空 4,980層(E と一致)。表の空の列の定義に C が正本と書いた",
    ),
    dict(
        path="inbox/note_census_tone_layer_flag_20261111.md",
        what="**Track E: トーンの層を示す列が手元に無い**(段の候補の表で `tone_enabled` が全部 0)。列の出所と、トーンのフォルダーの中の層を1作品ぶん",
        why_not_yet="**答えた: `tone_enabled` が真の層は構造 DB に 91,060層で全部が塗りの層(`mask_fill`)。段の候補の表は raster と vector なので母集団の外。** "
                    "1作品フォルダーぶんの構造の列を渡した。**画素はユーザーの承認(11-11「全部でいい」)で抽出側へ発注した**(4,784層、先に1頁で試す。"
                    "マスクそのものの画素の列を1つ足して頼んだ)",
    ),
    dict(
        path="inbox/note_q_e_census_hello_b_and_kuro_keshi_registered_20261111.md",
        what="**Track Q: b を持つ / 黒消しの登録を固定 / 便1 の対照の引き方の案**",
        why_not_yet="**受けた。** 対照の一覧を Q の案で引いた(`grey_stats_bin1_order.py`)",
    ),
    dict(
        path="inbox/note_q_census_order_grey_stats_bin1_approved_20261111.md",
        what="**Track Q: 階調の統計の便1 にユーザーの承認。対照の引き方と数を Q に渡してから発注**",
        why_not_yet="**一覧を引いた(825層、既知の3層を含む)。** 引き方と数を Q に渡した。Q の追補の後、**11-12 に抽出側へ発注した**",
    ),
    dict(
        path="inbox/note_census_empty_definition_20261111.md",
        what="**Track E: 「完全に空」の定義の提案(定義D)** —— 作者の裁定「画素が無くてもマスクがあれば空ではない」。表の空の列はマスクを見ていない",
        why_not_yet="**census で数え直して一致**(段の候補 53,289層の表で、画素0 4,977層 → 定義D 1,664層)。空の列の定義を器具に書いた(値は変えない。"
                    "描画できなかった15層は「測れない」)。便B の選択肢と機械の印を定義D にした(表は作者に出す前、行は不変)。定義D は作者の確認待ち",
    ),
    dict(
        path="inbox/note_census_order_grey_stats_20261111.md",
        what="**Track E → census: 抽出側への階調の統計の発注の起案**(小さい便1 → 大きい便2。ユーザーの承認あり)。対照の層の一覧を census が引く",
        why_not_yet="**保留(ユーザーの決定 11-11: 除外の track の登録を待つ)**。基盤の回送どおり、登録の後に census が対照の一覧を引いて出す",
    ),
    dict(
        path="inbox/reply_track_q_opened_20261111.md",
        what="**基盤: b(除外の判定)の track を立てた**(Track Q)。新しい画素の列の発注は Q の登録の後に census 経由",
        why_not_yet="**受けた。** a(テンプレート)の聞き取りの答えを Q と E に写した。**11-12 にユーザーが a の担当を census から E に改めた**(census は一覧・発注・列)",
    ),
    dict(
        path="inbox/note_census_a2_wording_and_empty_count_20261111.md",
        what="**Track E の訂正: 便A の空の層は97行に5**(census の「全体で1」は回収した16行の中の数で、述語が無かった)/ A-2 の一言の曝露は2行",
        why_not_yet="**受けた。** 器具の印字に母集団を書き、16行の中 1 / 97行の中 5 を両方出す(E と一致)",
    ),
    dict(
        path="inbox/deliver_occlusion_edge_stage2_crops_20261110.md",
        what="**抽出側 → 基盤の納品の写し(無効)**: 取り消し後に作られた第2段の切り出し。`note_occlusion_edge_stage2_crops_deleted_20261110.md` で全部消したと知らせがあった",
        why_not_yet="**census は写していない**(原稿の画素は census の木に無い)。作業なし",
    ),
    dict(
        path="inbox/note_p_order_layer_rows_300_20261107.md",
        what="**Track P の依頼: 300頁の層の行**(holdout8 と同じ64列。抽出側への発注 `push_p_order_300_pages_20261107.md` と名簿 CSV の写しつき)",
        why_not_yet="**構造の列を先に答えた**: 器具 `p_layer_rows.py`、全量は非公開。64列 + マスクの画素の数(供給元の表の値を写す。"
                    "**面の表 `>0/=255/1〜254`(キャンバス全体)と `mask_cover` `>=128/1〜127`(バッファの範囲)は区切りが違うので片方から作らない**)"
                    " + 第1段のカラーかモノクロか + 作業途中。"
                    "**11-10 に画素の列を入れた**: 抽出側の manifest(10便、sha256 照合)の値を写す。`black_among_drawn` / `drawn_gray_mean` / `preview_dark` は"
                    "manifest に無く空。既知セル M の872頁の表と重なる 6,412層で、manifest に無い空の層の描画色 451・形式 19 のほか値の違い 3層(読み手の版)",
    ),
    dict(
        path="inbox/reply_foundation_occlusion_edge_estimate_20261107.md",
        what="**抽出側 → 基盤の返事の写し**(遮蔽物の輪郭からの深さを受ける。見込み3〜4日)",
        why_not_yet="**宛先は基盤。** census の作業は無い",
    ),
    dict(
        path="inbox/note_m_order_layer_rows_holdout8_20261107.md",
        what="**Track M の発注: 標本外の8頁の層の行**(抽出側の 11-02 の層の表と同じ64列)",
        why_not_yet="**答えた**: 構造の19列を構造 DB から作り、画素の45列は空(画素は M が抽出側に発注済み)。"
                    "**既知セル: 抽出側の 872頁・72,839行と構造の19列が全行一致**。器具 `m_layer_rows.py`、全量は非公開",
    ),
    dict(
        path="inbox/push_m_order_holdout8_pages_20261107.md",
        what="**Track M → 抽出側の発注の写し**(8頁の層の画素とマスクのラスタ)",
        why_not_yet="**宛先は抽出側。** census の材料表の数を既知セルに使うと書いてある",
    ),
    dict(
        path="inbox/note_m_order_pages_with_mask_material_20261106.md",
        what="**Track M の発注: マスクの面の材料を持つ頁の一覧**(作者の承認「2と3を一緒にやる １を並行してだす」)",
        why_not_yet="**答えた**: `census/mask_material_pages.csv`(札ごと)/ 頁ごとの全量は非公開で M と基盤へ写し。"
                    "**材料 ≥ 3 は下限 1,394頁・上界 2,371頁・トーンを除いて 1,048頁**。既知セル(M の採用4頁)4/4 一致",
    ),
    dict(
        path="inbox/note_n_census_hamlabi_pages_20261107.md",
        what="**Track N: 2札の作品のタイルの13頁が、バイト同一の組に入るか**",
        why_not_yet="**答えた**: 13頁とも2札でバイト同一(違う4組には入らない)",
    ),
    dict(
        path="inbox/reply_census_wip_column_received_20261107.md",
        what="**Track L の受領: 作業途中の列を当てた** —— L の `done*` 25頁は 25頁とも `作業途中`、残した40頁は `裁定なし`",
        why_not_yet="**返信は要らない形。** L は現行の根拠を `裁定なし` ではなく裁定 R1 に置いている(census の但し書きどおり)",
    ),
    dict(
        path="inbox/note_n_census_a1_analog_source_20261106.md",
        what="**Track N: A1「アナログ主体」の出所は作者の 10-30 の言明**(作品単位・主体。段階の裁定ではない)",
        why_not_yet="**既に `author_rulings.csv` の1行目に在った**(10-30)。**census の前便の「裁定なし」は誤り** —— 段階の表だけを見た。"
                    "当たらなかった2作の答え(1作は構造 DB の外、1作は2札が同じ内容)も非公開の対応表に在った。"
                    "2札の作品はバイトでも同名 30組中26組が同一(11-06)",
    ),
    dict(
        path="inbox/reply_census_done_folder_answer_20261106.md",
        what="**抽出側の答え: `done*` についての作者の答えは、こちらのセッションに無い**(10-23 より前の会話は残っていない)",
        why_not_yet="**答えは基盤の作業記録に在った**(10-26 01:07 問い I / 01:23 問い L)。`wip_pages.py` の R2・R3",
    ),
    dict(
        path="inbox/note_l_ask_census_done_is_wip_20261106.md",
        what="**Track L の照会: 「途中のファイル」の列**(作者 11-06「done は途中のファイル … census に問い合わせる必要がある」)",
        why_not_yet="**列を作った**(`census/wip_pages.csv`、頁ごとは非公開の全量)。**作業途中 215頁・29フォルダー、裁定4件** —— "
                    "R1〜R3 は 10-26 に基盤経由で作者が答えていた(**問い L「全部同じ運用だ 共通して背景がない」は census の記録に無かった**)、"
                    "R4 は問いに出ていなかった8フォルダーへのユーザーの指示(11-06)。"
                    "**`page_versions.version_role` は代用しない**(872頁・途中の値が無い。規律13)",
    ),
    dict(
        path="inbox/note_n_census_process_period_overlap_20261106.md",
        what="**Track N の依頼: 工程と時期を分けたい**(A1 の5作の作品番号 / 同じ時期のアナログ・デジタルの候補 / 記入式の表)",
        why_not_yet="**問い1は答えた**: A1 の5作のうち作者の工程の裁定が在るのは1作だけ(札 2024b、アナログ/アナログ)。"
                    "**2作は裁定なし、1作は構造 DB に頁が無い、1作は母集団の外(札 2025)**。"
                    "**問い2・3(候補と表)は篩の列を決めてから**",
    ),
    dict(
        path="inbox/deliver_census_layer_bbox_and_face_alpha_20261104.md",
        what="**発注2件の納品**(線画の層の範囲 / 面の層のアルファ・マスクの値)。**宛先は census、写しは N・M・基盤**",
        why_not_yet="**統合した**: 材料は `LOCAL_CSV` の `l1_layer_bbox` / `face_layer_alpha_mask`、"
                    "公開表は `l1_layer_extent.csv` / `face_binary_alpha.csv`。"
                    "**N の問い(頁の座標とタイル)への答えは供給元のもので、census は照合していない**",
    ),
    dict(
        path="inbox/reply_census_sketch_set_counts_20261104.md",
        what="**下絵の層のフォルダーの全数の数え方の答え**: **census の数え方が正しい**"
             "(便の 7,013頁 / 46,327層 / 32,963 は除外の頁を含めた数。除くと 7,012 / 46,310 / 32,948)",
        why_not_yet="**数の表ではなく答え。** **こちらの公開表は前から除外の頁を除いた数で、動かない。** "
                    "**送られた CSV 3本に除外の頁は 0行**(先方の数え直し)",
    ),
    dict(
        path="inbox/deliver_occ_full_v4_20261103.md",
        what="**遮蔽の全数計測 `_v4`**(作者の規則: 下絵の層のフォルダーの中の層と `調整` を遮蔽物にしない。"
             "重みつきの被覆の列を足した。7,662頁・230,264層。除外の1頁を落とした)。**宛先は基盤で、census は写し**",
        why_not_yet="**遮蔽の採点は基盤の領分。** **sha256 は6本すべて便の先頭16桁と一致。** "
                    "**census が使ったのは `is_worksheet` の1列だけ** —— 構造 DB の祖先の鎖と `調整` の名前から引いた "
                    "32,857層と全層一致(`worksheet_folder_reach.csv` の既知セル)",
    ),
    dict(
        path="inbox/deliver_occ_full_v3_zlib_20261101.md",
        what="**遮蔽の全数計測 `_v3`**(zlib の頭の取り違えを直した読み手 `a1131bc` で、"
             "944頁を測り直した全頁の表。**巨大な CSV 6本もこちらの inbox に届いている**)。"
             "**宛先は基盤で、census は写し**",
        why_not_yet="**遮蔽の採点は基盤の領分**で、この集計は被覆を1列も持っていない。"
                    "**sha256 は7本すべて検証済み**(`occ_full_v3_20261101.sha256`)——"
                    "**読んでいないが、届いたものが壊れていないことは確かめた。** "
                    "**`_v2` の 27頁もこの 944頁に入っている**(先方の言明)",
    ),
    dict(
        path="inbox/reply_m_layer_mask_raster_20261101.md",
        what="**5頁のレイヤーマスクのラスタ 111枚と Q1〜Q9 の答え**"
             "(抽出側 → Track M。置き場は学習機の納品の木)。**census は写し**",
        why_not_yet="**宛先は Track M で、この集計はマスクのラスタを読まない**"
                    "(**原稿の絵を読まないのが条例10**)。"
                    "**census が取ったのは数と答えだけ** —— "
                    "**`init_color` はマスクごとに違う(111枚で 255 が 85 / 0 が 26)/ "
                    "この表の `PN2` の `mask_fill` 65枚のうち形が在るのは 19枚 / "
                    "`layer_type` の2の位についての先方の言明は、"
                    "こちらの全数の引き直しでは<ins>コマ枠フォルダー 8,734層で食い違う</ins>**"
                    "(`caveats.csv` の2つの行)。"
                    "**納品の木に 19 番目のフォルダーが増えたので、"
                    "`delivery.UNDECLARED_KNOWN` に名前で入れた**",
    ),
    dict(
        path="inbox/deliver_occ_full_v2_mono1bit_20261101.md",
        what="**遮蔽の全数計測 `_v2`**(1ビットの層を読めるようにして 2,777頁を測り直した。"
             "全頁の表で 7,663頁 / 230,383層)。**宛先は基盤で、census は写し**",
        why_not_yet="**遮蔽の採点は基盤の領分**で、この集計は被覆を1列も持っていない。"
                    "**巨大な CSV 本体はこちらの inbox に来ていない**(便と sha256 だけ)—— "
                    "**要るときに先方の `outbox` から取り寄せる。** "
                    "**census が受け取ったのは2つの数だけ** —— "
                    "**`empty` → `ok` が 6,538層、被覆が変わった層が約2万で全部増える向き"
                    "(減った層は 0)**。"
                    "**追補で分かった27頁は `_v2` でもまだ空である**"
                    "(`occ_v2_still_unread` の行)",
    ),
    dict(
        path="inbox/zlib_1bit_sample_planes_20261101.csv",
        what="**抜き取りで1ビットが見えた (頁, 層, 面)** 7,270行"
             "(本体 6,587面・2,804頁 / マスク 683面・192頁)",
        why_not_yet="**各面の先頭3ブロックの抜き取りで、全ブロックではない**"
                    "(先方が明記)—— **だから「1ビットの層の全数」として読めない。** "
                    "**この集計が取ったのは数2つだけ**(`pixel_format` の行): "
                    "**本体 6,587面は、モノクロ一覧の 6,506層と走査で漏れた 81層の和に"
                    "ちょうど一致した / モノクロ以外の層に1ビットは見つからなかった**",
    ),
    dict(
        path="inbox/note_m_propose_track_pattern_brush_20261101.md",
        what="**新 track「パターンブラシ」の起案**(Track M → 基盤。作者の裁定が根拠)",
        why_not_yet="**起案は基盤の領分**(新しい track を生やすのは `foundation`)。"
                    "**census が取ったのは但し書きだけ** —— "
                    "**線の出自は4つで、④ パターンブラシは同定する列が無く、"
                    "作者の裁定で凍結**(`caveats.csv` の行)。"
                    "**同定の列は持たない**(規律13)",
    ),
    dict(
        path="inbox/work_exports_works_20261030.csv",
        what="**作品フォルダーの中の画像ファイルの棚卸し**(290作品 / 画像 11,549 / "
             "**画像が 0 件の作品 89(頁 2,866)**)。**Track M 宛の便の写し**",
        why_not_yet="**画像は母集団の頁ではない**し、"
                    "**「書き出しの画像かどうかは判断していない」と先方が書いている**"
                    "(資料・素材・スキャンも同じ拡張子で混ざる)。"
                    "**census が受け取ったのは、この便が示した1件の食い違いだけ** —— "
                    "**年フォルダの直下に置かれた `.clip` が4つ在り、"
                    "作品フォルダーが無いのでこの棚卸しに入っていない**"
                    "(**構造 DB には頁として在る。だから 7,663 と 11,549 の母集団は"
                    "同じではない**)",
    ),
    dict(
        path="inbox/deliver_add1bit_layers_20261031.md",
        what="**1ビットの層を空として読んでいたための書き足し納品**"
             "(全層 priority65 に 149層・62頁 / カラー層に 60層)。"
             "**宛先は基盤と Track M で、census は写し**",
        why_not_yet="**だが納品の木を歩く表は数が動いた** —— "
                    "`occluder_balloon_two_sided.csv` の `undecidable` が **307 → 456**"
                    "(+149)。**判定できない層が増えたのであって、判定が増えたのではない**"
                    "(書き足し納品に素性の列が無い)。"
                    "**sha256 はこちらで引き直した** —— 150件 / 91件すべて一致。"
                    "**census はこの納品を発注していない**(「便が無いまま成果物ができる」形)",
    ),
    dict(
        path="inbox/occ_maskorigin_189_layers_20261030.csv",
        what="**原点を直して測り直した遮蔽の計測**(189頁 / 25,100層)",
        why_not_yet="**基盤の走行の材料で、この集計は遮蔽の被覆を1列も持っていない** —— "
                    "**写しとして置いてある**(`cov26_wide` が動いた層は先方の報告で "
                    "1,451層・124頁。**こちらでは引き直していない**)",
    ),
]


def audit_arrived() -> int:
    """**宣言した便が実在するか。** 無い便を「届いている」と書いたら指摘。"""
    import os
    bad = []
    print("  [届いているが未統合の便]")
    for a in ARRIVED_NOT_INTEGRATED:
        here = os.path.exists(a["path"])
        if not here:
            bad.append(a["path"])
        print(f"    {os.path.basename(a['path']):46s} "
              f"{'在る' if here else '**不在**'}  {a['what']}")
    for path in bad:
        print(f"    **{path} を「届いている」と書いたが、ファイルが無い**")
    return 1 if bad else 0


# **どの材料にも1件も入っていない母集団。** 「0件だった」ではなく「見ていない」
ABSENT = [
    dict(
        key="lip_files",
        predicate="`.lip` ファイル 1,986(異なり 1,224)/ 124,663層。"
                  "**母集団に入っている**(作者の決定 2026-10-27: 「入れる」)。"
                  "**ただし画素は1頁も無い**",
        n_pages=1986,
        measured_by="抽出側(um350)",
        as_of="2026-10-27",
        needs="**`.lip` の画素。** 便 n4 の `rendered` は**全行が空**で、"
              "抽出側の言明は**「描けなかったのではなく、描いていない」。** "
              "**描く発注を出すかどうかは、まだ誰も決めていない**",
        satisfied_when=("source", "lip_rendered"),
        caveat="**「母集団に入っている」と「全部の表に入っている」は別である** —— "
               "**名前の側(依頼7)と構造の側(依頼8)には前から入っていた**"
               "(437,561 = `.clip` 312,898 + `.lip` 124,663)。"
               "**素性の側(画素の分布)には 0 頁。** "
               "`ext_lip = 0` の行は「`.lip` を数えて 0 だった」ではなく"
               "**「その材料に `.lip` が無い」**(T126)。"
               "**形式ごとの行は `population_by_format.csv`**",
    ),
    dict(
        key="comicstudio_pages",
        predicate="**ComicStudio の頁。母集団に入れる**(ユーザーの決定 2026-10-30)。"
                  "**この集計には1頁も入っていない** —— "
                  "**0 は「数えて 0」ではなく「材料が無い」**(T126)",
        n_pages=0,
        measured_by="census track(**この集計に入っている行を数えた**)",
        as_of="2026-10-30",
        needs="**その場で取り直した頁の一覧**(`.cpg` のパスを鍵に、作品・年・層の"
              "ファイル数・バイト数・版)。**先方の 8月の調査の数(`.cpg` 4,144 / 作品 96)は"
              "引用であって在庫ではない** —— 先方自身が「数え直していない」と書いている。"
              "**9,653 との重なりも要る**(別形式なので別の頁のはずだが、測っていない)",
        satisfied_when=("source", "comicstudio_pages_list"),
        caveat="**表の形は census が決めた**(ユーザーの指示): "
               "**`.clip` の層の表に足さず、別の表を2本立てる** —— "
               "**埋まらない列が空で並ぶと「空」と「不明」が見分けられない**(T148)。"
               "**共有するのは両形式で同じ述語が引ける列だけ**"
               "(パス・名前・拡張子・バイト数・版・形式)。"
               "**`format` の3つめの値として `population_by_format.csv` に入る**",
    ),
    dict(
        key="other_drive_files",
        predicate="**もう1台のドライブ(D)の札 2025 / 2025b の下のファイル** —— "
                  "`.clip` 1,085 + `.lip` 100(約 19GB)。"
                  "**ディレクトリーを歩いて数えただけで、1つも開いていない**"
                  "(抽出側 2026-10-30 19:15)。**この集計には1頁も入っていない**",
        n_pages=1185,
        measured_by="抽出側(um350。**ディレクトリー歩行。ファイルは1つも開いていない**)",
        as_of="2026-10-30",
        needs="",   # **満たされた**(2026-10-31、1,185行の hash。読み取り誤り 0)
        satisfied_when=("source", "other_drive_inventory"),
        caveat="**2026-10-31 に hash が届き、被りが数になった** —— "
               "**母集団の 9,653 と1バイトも違わないファイルは 385**"
               "(異なりでは 245)、**残り 800 は母集団に無い。** "
               "`census/other_drive_overlap.csv` と `other_drive_twin_years.csv`。"
               "**同じ絵かどうかには届かない**(描き直し・保存し直しは別の hash)。"
               "**頁として同定していない。** F 側は `pages` の行がファイルなので"
               "同じ述語で 1,185 になるが、**重複も版も未測で、"
               "9,653頁との被りは 0 とも全部とも言えない**(hash が未着)。"
               "**中身が作者の言う編かも分からない** —— "
               "**名前が合う所までで、先方が「中身は見ていないので不明」と明記した**"
               "(条例6)。**同じ名前のフォルダーが2つの札の下に在り、`.clip` の数も"
               "同じ(40)** —— **hash が来るまで同じものか違うものか分からない。"
               "二重に数えない**(条例9)。"
               "**42組の編の表に無いフォルダーが2つ在る**(`.clip` 49 と 1)。"
               "**札 2026 はこの数に入っていない**(作者が対象外と決めた)",
    ),
]

# **値そのものが近日動く列。** 動いたらこの集計の数は古くなる(基盤 2026-10-26)
VOLATILE = [
    dict(
        column="drawn_ratio",
        scope="`v_layer_kind` = `mask_fill` の層",
        what="抽出側が読み手を直すと、いま 0 と読まれている値が 1 付近へ動く",
        why="`mask_fill`(トーン・べた塗り)の本体は `InitColor 255` = 全面で、0 は「空」ではない",
        n_affected_in_req3=11455,
        note="動かす前に一声もらう約束。**この集計の mask_fill 行は、その連絡で無効になる**",
    ),
]


def by_key(key: str) -> dict:
    """材料を**鍵で引く。** 添字で引くと、材料を1つ挿した日に別の CSV を読む
    (2026-10-26 に実際そうなった: `LOCAL_CSV[1]` が added33 から InitColor に変わった)。
    """
    for s in LOCAL_CSV:
        if s["key"] == key:
            return s
    raise KeyError(f"材料が宣言されていない: {key}")


# **`needs` が古くなっていないかの点検。**
# 2026-10-26 に `db_layers` の `needs` が「`.lip` 後の層数はまだ来ていない」と
# 書いたままで、**`db_all_layers`(437,561)がその更新だった** ——
# **同じ表の2行が食い違っていた。** 手で見つけたので、**次を器具が見つける形にする。**
#
# `satisfied_when = ("source", <鍵>)` は「その材料が `LOCAL_CSV` に在れば満たされた」。
# **満たされているのに `needs` が空でない行**は指摘。
# **満たされていないのに `needs` が空の行**も指摘(頼み忘れ)。


def audit_needs() -> int:
    """**この点検が届く範囲**(名前より狭く書く):

    - **届く**: 宣言した材料が `LOCAL_CSV` に入ったのに `needs` が残っている /
      入っていないのに `needs` が空(頼み忘れ)
    - **届かない**: **`satisfied_when` を宣言していない行**(`clip_files` のように
      条件なしの行は、何も点検されない)。そして**材料が届いても中身が
      その問いに答えていない場合** —— 鍵が在ることと、答えが在ることは別
    """
    rows = SUPPLIER_REPORTED + ABSENT
    have = {s["key"] for s in LOCAL_CSV}
    bad = []
    print("  [`needs` 欄の点検] 満たされた材料が来たのに `needs` が残っていないか")
    for s in rows:
        cond = s.get("satisfied_when")
        needs = (s.get("needs") or "").strip()
        if cond is None:
            state = "条件なし"
            ok = True
        else:
            kind, key = cond
            # **札ごとに分かれて届く納品が在る**(墨の濃さ2段目は6ファイル)——
            # **どれか1つを代表に選ぶと、残りが届かなくても満たされたことになる。**
            # だから**前綴りで見る形**を足した(2026-10-31)
            satisfied = ((kind == "source" and key in have)
                         or (kind == "source_prefix"
                             and any(h.startswith(key) for h in have)))
            # **「未着」と「届いているが未統合」を言い分ける** ——
            # 同じ語にすると、**入れ忘れが依頼待ちに見える**
            pending = any(a.get("supplies") == key for a in ARRIVED_NOT_INTEGRATED)
            state = (f"{key} は在る" if satisfied else
                     f"{key} は**届いているが未統合**" if pending else
                     f"{key} は未着")
            ok = (not needs) if satisfied else bool(needs)
            if not ok:
                bad.append((s["key"], state, needs))
        print(f"    {s['key']:16s} {state:28s} needs={'空' if not needs else '有り'}"
              f"  {'' if ok else '**食い違い**'}")
    if bad:
        for key, state, needs in bad:
            print(f"    **{key}: {state} なのに needs が"
                  f"{'残っている' if needs else '空'}**")
        return 1
    print("    食い違いなし")
    return 0


# **作者から直接受けた属性。** 受領 CSV ではなく**便そのもの**が材料なので、
# `LOCAL_CSV` と同じ名簿に入れない —— **行の数が「層」や「頁」ではなく「言明」である。**
# **測定ではないので、`measured_by` ではなく「誰が言ったか」を書く**(条例6)
AUTHOR_NOTICES = [
    dict(
        source="`note_m_glossary_entries_pattern_brush_and_tone_20261101.md`"
               " + `note_m_propose_track_pattern_brush_20261101.md`",
        supplier="作者 —— Track M 経由",
        as_of="2026-11-01",
        n_rows=2,
        note='**パターンブラシの裁定と、トーンレイヤの構成の説明** → `caveats.csv` の2行。'
             '**どちらも「track に限定しないナレッジ」だと作者が判断した**(逐語: '
             '「**これはトラックに限定しないナレッジなのでcensus か抽出だと思うが、'
             'どちらがいいだろうか**」→「**用語集に置くのが良さそうだ**」)。'
             '**用語集は基盤の文書**なので追記は基盤が行う —— '
             '**census が持つのは但し書きの側**: **④ パターンブラシは同定する列が無く'
             '(名前でも構造でも画素でも引けない)、作者の裁定で凍結** / '
             '**`tone_density_pct` から役(ベース / 陰影)を引く列は信頼できない** '
             '——「**このルールは現実の運用ではあまり守られていないことが多かった**」',
    ),
    dict(
        source="`note_n_*_20261030.md`(3通)",
        supplier="作者 —— Track N 経由",
        as_of="2026-10-30",
        n_rows=4,
        note='**作者の裁定3件と、この表についての但し書き1件** → `author_rulings.csv`。**census は作者に直接聞いていない**(Track N 経由)。**作者の言葉をそのまま引く。** **対象の名前は公開物に書かない** —— 対応は `data/census_full/author_rulings_subjects.csv`(`.gitignore` 配下)。**5つのうち1つは構造 DB の外に在り、残り4つも候補が1対1に決まっていない**',
    ),
    dict(
        source="`note_n_author_stage_rulings_20261031.md`",
        supplier="作者 —— Track N 経由(記入式の表)",
        as_of="2026-10-31",
        n_rows=11,
        note='**制作の方式の裁定11組** → `author_process.csv`。**単位は(年の札, 作品フォルダー)で、頁ではない。** **下絵と線画を別の列で聞いた** —— **下絵は11組すべてアナログで分散がゼロ**なので、**1列に潰すと2段が同じ札になる。** **時期の効果として読めない**(アナログ線画の3組はすべて 2024 系の札に固まっている)。**`device_note` の「未記載」は「iPad ではない」ではない**(作者は4組にだけ書いた)。**仕上げの列は無い** —— 「在れば備考に書く」約束だったが、どの行にも書かれていない',
    ),
    dict(
        source="`note_m_census_caveat_column_and_5_pages_20261031.md` + `note_m_census_caveat_is_permanent_20261101.md`",
        supplier="作者 —— Track M 経由(**発注は作者の直接の指示**)",
        as_of="2026-10-31",
        n_rows=5,
        note='**頁の但し書き5件** → `page_notes.csv`。**作者の指示**: 「**今回外した５点について、国勢調査にそれぞれの作品(頁)行に但し書きをつけるようにしてほしい(但し書きカラムがなければ追加するようにも依頼) セッションの記憶では今のような作品の事情はいずれ忘れてしまう**」。**翌日、一度きりの欄ではないと作者が決めた**: 「**そういった作品は見つけ次第但し書きで判断できるようにしていこう**」—— **常設の仕組みである。** **5件のうち3件は作者の裁定、2件は Track M の測定。** **内容はここで引き直していない**(条例5・条例6)。**頁のパスは `data/census_full/page_notes_subjects.csv`**',
    ),
]
