---
name: census-delivery-intake
description: Use in the census tree when a delivery or order is handled — deliver_*, 納品, push_census_order_*, sha256 -c, 対応表, data/census_full へ移す, data/census へ写す, sources.py に登録, 抽出側への発注 — and in any tree that receives files copied from census.
---

# census の納品の受け入れ(条件規則。census の引き継ぎ書 §2 から移した、ユーザー承認 2026-12-13)

**納品は、本文(`deliver_*.md`)と `.sha256` が在って初めて着いた。「済んだ」は納品ではない**(基本法 §4、用語集 §13)。

1. `find inbox -newermt '<前回の確認時刻>' -maxdepth 1`(起点は前回の確認時刻)
2. 納品: `sed 's/\r$//;s#\\#/#g' X.sha256 | sha256sum -c` → 鍵と順が発注の一覧と同じ・ファイルの組が対応表と同じ → 画素の数・表示の印を census の表と照らす(**ComicStudio は cs_v3 の `n_px_canvas`。`n_px` は画布の外も数える**。表示は祖先まで —— スキル `layer-visibility`)。**頼み手の本文の事実も表で照らす**
3. `data/census_full/<sub>/` へ移し、頼み手の木の `data/census/<name>/` へ写す(`git check-ignore -q` と sha を写した先で)
4. `outbox/reply_*.md`(見出しの時刻は `date`)→ 宛先の inbox と `../lineart/inbox/` へ
5. `sources.py` に登録(届いて未統合の頭へ。発注の行の「未着」を「<日付> に着いた」へ)
6. 門: `build_census.py` の末尾が「指摘なし」**&&** `control_name_leak.py census` が PASS **&&** commit **&&** push(`census/*.csv` は add しない)
7. 宛先だけを SendMessage 1行で起こす。**相手が頼んで待っている納品の返事は起こす**、写し・受領では起こさない(基本法 §4)

## 抽出側への発注
- 承認はユーザーのもの。**頼み手が便でユーザーの承認を取り次いだときは、逐語と時刻が書いてあるかを見る。それで動いたら、取り次がれた承認で動いたと自分のユーザーに報告する**(基本法 §4、ユーザー 2026-12-13 が LS の案を採った)。逐語と時刻が無ければ直接確かめる
- SCP → `dir` で着弾確認 → push の控えの末尾に配送記録 → 写しを配る → `extract` を起こす
- .cpg の層の発注は `tools/census/cpg_order_check_20261212.py <一覧>` で照らし、a 札 v4 を門にする
