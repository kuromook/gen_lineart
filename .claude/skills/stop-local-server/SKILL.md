---
name: stop-local-server
description: Use when closing, stopping or restarting a local screen or server — 画面を閉じる / とじる / 止める, 聞き取りの台, interview_server.py, a port like :87xx, pkill, kill — or when reporting how many answers a closed hearing screen received.
---

# 手元の画面・サーバーを止める(条件規則。L の案、ユーザー承認 2026-12-13)

1. **答えを先に数える**: 閉じる前に答えの表(`*_answers.jsonl` など)の行数と最後の受信時刻を数え、記録に書く(L、12-03: 20 行入っていた画面を「0 行」と記録し報告した)
2. `ss -ltnp 'sport = :<port>'` で PID を引く
3. `/proc/<PID>/cwd` と `ps -o args= -p <PID>` で**自分の木の台か**確かめる(L、12-13: 開いていた :8774 は Q の台だった)。他の木の台は止めない
4. `kill <PID>`
5. **`pkill -f` は打たない** —— パターンが自分のシェルのコマンド行に一致して自分を落とす(L、12-03、終了 144。T-M8 族、基本法 §5 の `ps|grep` と同じ形)
