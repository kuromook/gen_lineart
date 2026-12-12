---
name: same-page-copies
description: Use when a page may appear twice in a population, sample or label table — 写し, 同じ頁, 同じページ, バックアップ, 再録, 販売用, Ebook, 年をまたいだ, copy_group, page_file_copies, content_same_pages, 遅い方 / 新しい方 / 古い方 / 代表 — or when dropping or copying labels between such pages.
---

# 同じ頁が2回入る(条件規則。Q の案、ユーザー承認 2026-12-13)

規則の正本: 用語集 §8(年代札・代表)と **§8b**(バイトが違って中身が同じ頁)。ここには写さない。

1. **組の種類を先に決める**: バイト同一(`f_sha256`、census `page_file_copies`)/ 中身が同じでバイト違い(census 中身が同じ頁 **v2** の `keep`・`kept_by`)/ .cpg は `cpg_page_file_copies_v1`。**写しの組・中身が同じ頁・版(どれが原稿データか)は別の表**
2. 残す方は §8・§8b の規則と census の列で引く。**名前・相対パス・mtime で決めない。手元で決め直さない**
3. 表で組にならない版の組(販売用・Ebook など)は、**引くときだけ**1候補にして前後の数を印字する。母集団は変えない(規律9-5)
4. 札を遅い方へ写すかは §8b(バイト同一は写す、ユーザー 12-09)
5. 「代表」を単独で使わない —— 畳んだ量の名前か作者の裁定か、毎回書く(T148)
