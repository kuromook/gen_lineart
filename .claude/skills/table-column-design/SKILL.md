---
name: table-column-design
description: Use when adding a column to a table that other trees will read, handing a table over, or reading a received table whose column may be blank — 列を足す, 保留, 該当なし, 組の外, 未判定, keep, kept_by, 空欄.
---

# 空欄に意味を持たせない(条件規則。PC の案、ユーザー承認 2026-12-13)

1. **「該当なし」「保留」「未判定」「組の外」を空欄で区別しない。値で書く**(例 `keep` = 1 / 0 / 保留 / 組の外)
2. 列を足したら、**値の一覧と数を印字**して渡す。列名に述語を入れる(用語集 §13: 同じ列名で述語が違う実例)
3. 受け手は使う前に**列の値の一覧を印字**する。空欄が2つ以上の意味を持ちうるなら作り手に聞く
4. 実例: 中身が同じ頁 v2 で、`keep` 空 + `kept_by` 空 = 組の外、`keep` 空 + `kept_by` あり = 保留。PC は最初両方を保留と数えた(12-12、印字の前に気づいた)
