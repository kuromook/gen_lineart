#!/usr/bin/env python
"""**中身が同じでバイトが違う頁の組 v1(案)** —— 基盤の通達 `note_all_same_page_across_years_decided_20261210.md`
(ユーザー 12-10: 残すのは「新しい方」/ 列を census に「作らせる」/ 何が一致すれば同じ中身かは census が案を出す)。

**census の案(v1)**: 画は開かない。census の画素の表(`full_clip_pixels_layers_merged.csv`、.clip だけ)から
頁の**中身の署名** = (画布の px の幅・高さ, 層ごとの (layer_id, render_status, n_px_a_gt0, bbox) の集合) を作り、
署名が同じ頁を一組にする。R3d・R3f の門の署名(画布・候補の層の id と描いた画素の数)を**頁の全層**へ広げたもの。
- **名前は使わない。** 署名がそろわない頁を「別の中身」とは言わない(層を1枚足しただけの再保存は別の署名になる)
- 落とすもの(規律9): .lip(画素が無い)/ 画素の表に無い .clip / 描いた画素が頁の全層で 0 の頁(空の型紙が全部一組になるため)
- 既知セル(そろわなければ止まる): PC16 の組(面の列が完全一致)・R3c の組(抽出側の言明)。
  正の対照: バイト同一の組(`f_sha256`)は全部同じ署名になるはず(ならなければ止まる)
- 参考に、層の id を外した署名(画布・(render_status, n_px, bbox) の多重集合)でそろう組の数も印字する(組にはしない)

**列**(1行1頁、署名を持つ .clip): page_path, year_label, f_sha256, content_sig(署名の sha256 先頭16), content_group,
content_group_size(頁), content_group_n_bytes(相異なる f_sha256 の数), bytes_differ(組の中にバイトの違う頁が在る),
newest_in_group(年代札が最も後ろ。札の順は年の数 → 接尾辞 なし < b < c), newest_tie(最も後ろの札に相異なるバイトが2つ以上)/
n_drawn_layers(署名の中で描いた層の数)/ n_unreadable_nonfolder(フォルダーでないのに描けなかった層の数。署名では -1 として入る)。
**描いた層が少ない署名は薄い** —— 紙と枠だけの空の型紙の頁が一組に束ねられる(中身は本当に同じだが「新しい方を残す」の意味が薄い)。
門にするかは基盤・ユーザーへ上げる(この器具は落とさず列で印字する)
**「新しい方を残す」はバイトの違う組にだけ当たる**(バイト同一は古い方、作者 10-28)。この器具は印を付けるだけで、どれを残すかは使う側。

出力 `data/census_full/content_same_pages_v1_20261210.csv`(非公開)

    ./venv/bin/python tools/census/content_same_pages_v1.py
"""
import collections
import csv
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PX = os.path.join(ROOT, "data", "census_full", "full_clip_pixels_layers_merged.csv")
OUT = os.path.join(ROOT, "data", "census_full", "content_same_pages_v1_20261210.csv")
KNOWN = [("PC16", r"F:\manuscripts\2017\mars\mars_manuscript\page0016.clip",
          r"F:\manuscripts\2018\comics4\mars_v2\mars_manuscript\page0016.clip"),
         ("R3c", r"F:\manuscripts\2018\toramusume1\illust20172.clip",
          r"F:\manuscripts\2018\toramusume2\2\page0003.clip")]


def tag_key(y):
    m = re.fullmatch(r"(\d{4})([a-z]?)", y)
    return (int(m.group(1)), m.group(2)) if m else (9999, y)


def main() -> int:
    print("[中身が同じでバイトが違う頁の組 v1(census の案、基盤の通達 12-10)]")
    c = db.connect()
    pages = {p: (w, h) for p, w, h in c.execute("select page_path, v_canvas_px_w, v_canvas_px_h from pages").fetchall()}
    fsha = dict(c.execute("select page_path, f_sha256 from file_hashes").fetchall())
    L = collections.defaultdict(list)
    UNREAD = collections.Counter()
    for r in csv.DictReader(open(PX, encoding="utf-8")):
        n = int(r["n_px_a_gt0"]) if r["n_px_a_gt0"] not in ("", None) else -1
        L[r["page_path"]].append((int(r["layer_id"]), r["render_status"], n,
                                  r["bbox_x0"], r["bbox_y0"], r["bbox_x1"], r["bbox_y1"]))
        if r["render_status"] == "描画できなかった" and not r["render_error"].startswith("フォルダー"):
            UNREAD[r["page_path"]] += 1
    drop = collections.Counter()
    sig, sig_noid = {}, {}
    for p in sorted(pages):
        if not p.lower().endswith(".clip"):
            drop["形式が .clip でない(画素が無い)"] += 1; continue
        if p not in L:
            drop["画素の表に無い .clip"] += 1; continue
        if sum(max(x[2], 0) for x in L[p]) == 0:
            drop["頁の全層で描いた画素 0"] += 1; continue
        body = repr((pages[p], sorted(L[p])))
        sig[p] = hashlib.sha256(body.encode()).hexdigest()[:16]
        sig_noid[p] = hashlib.sha256(repr((pages[p], sorted(x[1:] for x in L[p]))).encode()).hexdigest()[:16]
    print(f"    頁 {len(pages):,} → 署名を持つ .clip {len(sig):,}。落とした: " + " / ".join(f"{a} {b:,}" for a, b in drop.most_common()))

    bad = collections.Counter()
    for lab, a, b in KNOWN:
        ok = a in sig and b in sig and sig[a] == sig[b]
        print(f"    既知セル {lab}: 署名がそろう {ok}(バイトが違う {fsha.get(a) != fsha.get(b)})")
        if not ok:
            bad[f"既知セル {lab}"] += 1
    by_bytes = collections.defaultdict(set)
    for p in sig:
        by_bytes[fsha.get(p)].add(sig[p])
    nb = sum(1 for v in by_bytes.values() if len(v) > 1)
    print(f"    正の対照: バイト同一の組で署名が割れた組 {nb}(相異なる f_sha256 {len(by_bytes):,})")
    if nb:
        bad["バイト同一で署名が割れる"] += 1

    grp = collections.defaultdict(list)
    for p, s in sig.items():
        grp[s].append(p)
    rows = []
    gid = {s: f"cs{j:05d}" for j, s in enumerate(sorted(s for s, v in grp.items() if len(v) > 1), 1)}
    for s, ps in grp.items():
        nbytes = len({fsha.get(p) for p in ps})
        yk = {p: p.split("\\")[2] for p in ps}
        top = max(tag_key(yk[p]) for p in ps)
        top_bytes = {fsha.get(p) for p in ps if tag_key(yk[p]) == top}
        for p in ps:
            rows.append(dict(page_path=p, year_label=yk[p], f_sha256=fsha.get(p), content_sig=s,
                             content_group=gid.get(s, ""), content_group_size=len(ps), content_group_n_bytes=nbytes,
                             bytes_differ=int(nbytes > 1), newest_in_group=int(len(ps) > 1 and tag_key(yk[p]) == top),
                             newest_tie=int(nbytes > 1 and len(top_bytes) > 1),
                             n_drawn_layers=sum(1 for x in L[p] if x[1] == "描いた"),
                             n_unreadable_nonfolder=UNREAD[p]))
    multi = [s for s, v in grp.items() if len(v) > 1]
    diff = [s for s in multi if len({fsha.get(p) for p in grp[s]}) > 1]
    print(f"    署名で組になる組 {len(multi):,}(頁 {sum(len(grp[s]) for s in multi):,})/ うちバイトが違う頁を含む組 "
          f"{len(diff):,}(頁 {sum(len(grp[s]) for s in diff):,}、相異なるバイト {sum(len({fsha.get(p) for p in grp[s]}) for s in diff):,})")
    tie = [s for s in diff if any(r["newest_tie"] for r in rows if r["content_sig"] == s)]
    print(f"    バイトが違う組のうち、最も後ろの年代札に相異なるバイトが2つ以上(札で新しい方が決まらない){len(tie):,}")
    span = collections.Counter("年をまたぐ" if len({p.split('\\')[2] for p in grp[s]}) > 1 else "同じ札" for s in diff)
    print("        バイトが違う組の札: " + " / ".join(f"{a} {b}" for a, b in span.most_common()))
    sz = collections.Counter(len({fsha.get(p) for p in grp[s]}) for s in diff)
    print("        組の中の相異なるバイトの数: " + " / ".join(f"{a} → {b} 組" for a, b in sorted(sz.items())))
    dd = collections.Counter()
    for s_ in diff:
        r0 = next(r for r in rows if r["content_sig"] == s_)
        dd[("描いた層 " + (str(r0["n_drawn_layers"]) if r0["n_drawn_layers"] < 5 else "5以上"),
            "フォルダーでない描けない層あり" if r0["n_unreadable_nonfolder"] else "")] += 1
    print("        バイトが違う組を、署名の中の描いた層の数で(薄い署名は空の型紙の頁が束になる): "
          + " / ".join(f"{a}{('・' + b) if b else ''} {n}" for (a, b), n in sorted(dd.items())))
    gn = collections.defaultdict(list)
    for p, s in sig_noid.items():
        gn[s].append(p)
    dn = [s for s, v in gn.items() if len({fsha.get(p) for p in v}) > 1]
    print(f"    参考(組にしない): 層の id を外した署名でバイトの違う頁を含む組 {len(dn):,}(id 付きの {len(diff):,} との差 {len(dn) - len(diff):+,})")
    if bad:
        for k, v in bad.items():
            print(f"    **止まる** {k}")
        return 1
    rows.sort(key=lambda r: r["page_path"])
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"    → {OUT}({len(rows):,} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
