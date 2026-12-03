#!/usr/bin/env python
"""**L: 線画の層と塗りの層(塗りつぶし層・トーン)が別の層に分かれている頁を、2作品の外で数える**
(Track L の依頼 `note_l_census_enclosed_fill_pages_20261203.md`。ユーザー 12-03 の決定を受けた L の問い)。

**数えるだけ。規則にしない**(規律13)。**新しい列は作らない** —— 既にある列だけで数え、
**無い列は「無い」と印字する**。抽出の発注ではない。

- 母集団: 構造 DB の `.clip` の頁。門(最初に当たった理由で数える。規律9): 恒久除外 / 作品 `ako6`・`ako7`(L の手元)/
  構造 DB に層が無い
- 線画の層 = フォルダーでない・raster か vector・名前の当て方(`name_rule`)= 清書・描いた画素 > 0(画素の表)。
  **名前の側の列**(役割の表 v3 と同じ当て方。素性で確かめていない)
- 塗りつぶし層 = `v_layer_kind` = `mask_fill` で `tone_enabled` = 0。**ベタの同定ではない** —— raster に墨で塗った
  ベタはこの列に出ない。トーン = `tone_enabled` = 1(`.clip` では全部 `mask_fill`)。**塗りつぶし層の本体の画素は
  ほぼ 0 で形はマスクの側**なので、画素の門は掛けない(構造の数)
- 名前に「ベタ」を含む層(フォルダーでない)= **名前の側の別の列**。上の構造の列と同じ行に並べるが、一致とは読まない
- コマ枠 = `v_layer_kind` = `frame_folder`(CSP のコマ枠フォルダー)。**ラスタで描いたコマ枠は出ない**
- a 札 = a v12 の `template_excluded`(上の各列の層のうち)。**Q の除外札の全数の列は census に無い**(印字する)
- 層の画が納品済み = 構造 DB の `deliveries`(item = layer)に在る。**10-26 の4便だけの記録**で、その後の便の画は
  頁×層の列にまとまっていない(印字する)
- 線画の層に塗りが入った頁を見分ける全数の列は **無い**。部分の材料として、墨の濃さの聞き取り(作者の答え 68層)で
  「線画とベタ(線の層にベタも塗った)」と答えた層の数を頁ごとに添える(聞いた層の外は空)

出力は `data/census_full/l_fill/`(非公開・追跡しない)。
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402
from stage_hearing import name_rule  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
OUTD = os.path.join(D, "l_fill")
PIX = os.path.join(D, "full_clip_pixels_layers_merged.csv")
AV12 = os.path.join(D, "a_verdict_v12_20261126.csv")
LFA = os.path.join(D, "lineart_fill_answers_20261107.csv")
OUTSIDE = ("ako6", "ako7")
MIXED = "線画とベタ(線の層にベタも塗った)"


def main() -> int:
    print("[L: 線画の層と塗りの層が分かれた頁(Track L の依頼)]")
    c = db.connect()
    pages = {p: dict(year=y, work=w) for p, y, w in c.execute(
        "select page_path, year, work from pages where format = 'clip'").fetchall()}
    L = collections.defaultdict(dict)
    for p, i, n, fo, k, te in c.execute(
            "select l.page_path, l.layer_id, coalesce(l.name, ''), l.folder, v.v_layer_kind, l.tone_enabled "
            "from layers l join v_layer_kind v using (page_path, layer_id) join pages p using (page_path) "
            "where p.format = 'clip'").fetchall():
        L[p][i] = dict(name=n, folder=bool(fo), kind=k, tone=bool(te))
    deliv = {(p, int(i)) for p, i in c.execute(
        "select page_path, layer_id from deliveries where item = 'layer' and layer_id is not null").fetchall()}
    ex = exclusions.load()
    keep, drop = [], collections.Counter()
    for p in sorted(pages):
        if p in ex:
            drop["1 恒久除外"] += 1; continue
        if pages[p]["work"] in OUTSIDE:
            drop["2 作品 ako6・ako7(L の手元)"] += 1; continue
        if p not in L:
            drop["3 構造 DB に層が無い"] += 1; continue
        keep.append(p)
    print(f"    `.clip` の頁 {len(pages):,} → **{len(keep):,}**(最初に当たった理由で数える)")
    for k in sorted(drop):
        print(f"      {drop[k]:5d}  {k}")
    ks = set(keep)
    av = {(r["page_path"], int(r["layer_id"])): r["a_verdict_v12"]
          for r in csv.DictReader(open(AV12, encoding="utf-8")) if r["page_path"] in ks}
    pix = {}
    for r in csv.DictReader(open(PIX, encoding="utf-8")):
        if r["page_path"] in ks:
            pix[(r["page_path"], int(r["layer_id"]))] = (
                int(r["n_px_a_gt0"]) if r["render_status"] == "描いた" and r["n_px_a_gt0"] not in ("", None) else 0)
    mixed = collections.Counter()
    asked = collections.Counter()
    for r in csv.DictReader(open(LFA, encoding="utf-8")):
        asked[r["page_path"]] += 1
        mixed[r["page_path"]] += r["answer"] == MIXED

    rows = []
    for p in keep:
        n = collections.Counter()
        for i, x in L[p].items():
            if x["folder"]:
                n["frame"] += x["kind"] == "frame_folder"
                continue
            role = None
            if x["kind"] in ("raster", "vector") and name_rule(x["name"]) == "清書" and pix.get((p, i), 0) > 0:
                role = "line"
            elif x["kind"] == "mask_fill" and x["tone"]:
                role = "tone"
            elif x["kind"] == "mask_fill":
                role = "fill"
            elif x["tone"]:
                role = "tone"
            if "ベタ" in x["name"]:
                n["name_beta"] += 1
            if role:
                n[role] += 1
                n[role + "_a"] += av.get((p, i)) == "template_excluded"
                n[role + "_deliv"] += (p, i) in deliv
        sep = int(n["line"] > 0 and (n["fill"] + n["tone"]) > 0)
        rows.append(dict(page_path=p, work=pages[p]["work"], year_tag=pages[p]["year"],
                         n_line_name_rule=n["line"], n_fill_layer=n["fill"], n_tone_layer=n["tone"],
                         n_name_has_beta=n["name_beta"], n_frame_folder=n["frame"], has_frame_folder=int(n["frame"] > 0),
                         n_line_a_v12=n["line_a"], n_fill_a_v12=n["fill_a"], n_tone_a_v12=n["tone_a"],
                         n_line_png_delivered=n["line_deliv"], n_fill_png_delivered=n["fill_deliv"],
                         n_tone_png_delivered=n["tone_deliv"],
                         lineart_fill_asked_layers=asked[p], lineart_fill_answer_mixed=mixed[p],
                         separated=sep))
    S = [r for r in rows if r["separated"]]
    print(f"\n[1] 線画の層(名前)が1つ以上 かつ 塗りつぶし層かトーンが1つ以上: **{len(S):,} / {len(rows):,} 頁**"
          f"(作品 {len({r['work'] for r in S})} / {len({r['work'] for r in rows})})")
    print("    落ちた頁の理由: " + " / ".join(f"{k} {v:,}" for k, v in collections.Counter(
        "線画の層 0・塗り 0" if not r["n_line_name_rule"] and not (r["n_fill_layer"] + r["n_tone_layer"])
        else "線画の層 0" if not r["n_line_name_rule"] else "塗りつぶし層・トーン 0"
        for r in rows if not r["separated"]).most_common()))
    print(f"    うち 塗りつぶし層が在る {sum(r['n_fill_layer'] > 0 for r in S):,} / トーンが在る {sum(r['n_tone_layer'] > 0 for r in S):,} / "
          f"両方 {sum(r['n_fill_layer'] > 0 and r['n_tone_layer'] > 0 for r in S):,} / コマ枠フォルダーが在る {sum(r['has_frame_folder'] for r in S):,}")
    T = lambda k: sum(r[k] for r in S)  # noqa: E731
    print(f"    層の計: 線画 {T('n_line_name_rule'):,}(a v12 で落ちる {T('n_line_a_v12'):,})/ 塗りつぶし層 {T('n_fill_layer'):,}"
          f"(同 {T('n_fill_a_v12'):,})/ トーン {T('n_tone_layer'):,}(同 {T('n_tone_a_v12'):,})/ 名前にベタ {T('n_name_has_beta'):,}")
    print(f"    層の画が納品済み(DB の deliveries、10-26 の4便): 線画 {T('n_line_png_delivered'):,} / 塗りつぶし層 {T('n_fill_png_delivered'):,}"
          f" / トーン {T('n_tone_png_delivered'):,}(頁 {sum((r['n_line_png_delivered'] + r['n_fill_png_delivered'] + r['n_tone_png_delivered']) > 0 for r in S)})")
    print(f"    線画に塗りが入った層の作者の答え(68層だけ聞いた): 聞いた層の在る頁 {sum(r['lineart_fill_asked_layers'] > 0 for r in S)} / "
          f"「線画とベタ」の層の在る頁 {sum(r['lineart_fill_answer_mixed'] > 0 for r in S)}(層 {T('lineart_fill_answer_mixed')})")
    print("    Q の除外札の全数の列: census に無い")
    print("\n[2] 年代札ごと(分かれた頁 / 門を通った頁):")
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["year_tag"]][1] += 1; by[r["year_tag"]][0] += r["separated"]
    for y in sorted(by):
        print(f"      {y:6s} {by[y][0]:5d} / {by[y][1]:5d}")
    print("\n[3] 作品ごと(分かれた頁が1つ以上の作品、分かれた頁 / 門を通った頁 / うちコマ枠フォルダーの在る分かれた頁):")
    bw = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        bw[r["work"]][1] += 1; bw[r["work"]][0] += r["separated"]; bw[r["work"]][2] += r["separated"] and r["has_frame_folder"]
    for w in sorted(bw, key=lambda w: (-bw[w][0], str(w))):
        if bw[w][0]:
            print(f"      {str(w):24s} {bw[w][0]:4d} / {bw[w][1]:4d} / {bw[w][2]:4d}")
    print(f"      (分かれた頁の無い作品 {sum(1 for w in bw if not bw[w][0])})")
    os.makedirs(OUTD, exist_ok=True)
    out = os.path.join(OUTD, "l_enclosed_fill_pages_20261203.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"    → data/census_full/l_fill/l_enclosed_fill_pages_20261203.csv({len(rows)} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
