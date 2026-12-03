#!/usr/bin/env python
"""**panel-cut へ渡す層の表: コマ・塗り・線画の層を構造 DB の登録情報から取り出す**(共通基盤の方針
`note_foundation_census_panel_cut_20261203.md` の 1。ユーザー 12-03)。

**取り出すだけ。同定しない**(規律13)。推しの列は名前に `guess` と書き、測れる的中率は印字する。
**a v12 の門は掛けない**(ユーザーの決定: 線で囲われたトーンの面は対象)。外さなかった数を印字する。
画素の発注はしない(範囲と順はユーザーの承認の後)。

- 母集団: 構造 DB の `.clip` の頁。門: 恒久除外 / 構造 DB に層が無い(理由別に数える。規律9)
- 層の役(1層に1つ。上から最初に当たったもの):
  - `koma_folder`: `v_layer_kind` = `frame_folder`(CSP のコマ枠フォルダー)。`koma_frames` の行の有無と読めなかった印を添える
  - `fill_layer`: `mask_fill` で `tone_enabled` = 0(塗りつぶし層。**ベタの同定ではない**)
  - `tone_layer`: `tone_enabled` = 1
  - `koma_raster_name_guess`: Q の名前の候補の表(`q_rasterized_frames_name_candidates_20261120.csv`)に在る層。**推し(名前)**
  - `line_and_fill_name_guess`: raster か vector で、名前に「線画」と「ベタ」が両方(線画とベタの混成の名前)。**推し(名前)**
  - `ink_fill_name_guess`: raster か vector で、名前(NFKC・casefold)が `black|ベタ|べた|塗り` を含むか「黒」だけ。
    文字・フチ・淵・グラデを含む名前は外す。**推し(名前)。的中率は測れない(作者の答えの列が無い)**
  - `line_name_guess`: raster か vector で 名前の当て方 = 清書・描いた画素 > 0。**推し(名前)**。
    的中率は役割の表 v3 の作者の答え(聞いた層だけ)で印字する
- 画素の列は既にある表から写すだけ(新しい画素の列は作らない)

出力は `data/census_full/panel_cut/`(非公開・追跡しない)。
"""
import collections
import csv
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db  # noqa: E402
import exclusions  # noqa: E402
from stage_hearing import name_rule  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "census_full")
OUTD = os.path.join(D, "panel_cut")
PIX = os.path.join(D, "full_clip_pixels_layers_merged.csv")
AV12 = os.path.join(D, "a_verdict_v12_20261126.csv")
QRF = os.path.join(D, "q_rasterized_frames_name_candidates_20261120.csv")
ROLE = os.path.join(D, "layer_role_table_20261112_v3.csv")
INK = re.compile(r"black|ベタ|べた|塗り|^黒$")
NOT_INK = re.compile(r"文字|フチ|淵|グラデ")


def norm(n):
    return unicodedata.normalize("NFKC", n or "").strip().casefold()


def main() -> int:
    print("[panel-cut へ渡す層の表(共通基盤の方針 12-03)]")
    rr = [r for r in csv.DictReader(open(ROLE, encoding="utf-8")) if r["author_stage_excl_textish"]]
    hit = sum(r["name_rule"] == "清書" and r["author_stage_excl_textish"] == "清書" for r in rr)
    said = sum(r["name_rule"] == "清書" for r in rr)
    pos = sum(r["author_stage_excl_textish"] == "清書" for r in rr)
    print(f"    line_name_guess の的中(役割の表 v3 の作者の答え {len(rr)} 層だけ。聞いた層は無作為でない): "
          f"名前が清書 {said} のうち作者も清書 {hit}(的中 {hit / said:.3f})/ 作者が清書 {pos} のうち名前も清書 {hit}"
          f"(取りこぼし {1 - hit / pos:.3f})")
    c = db.connect()
    pages = {p: dict(year=y, work=w) for p, y, w in c.execute(
        "select page_path, year, work from pages where format = 'clip'").fetchall()}
    L = collections.defaultdict(dict)
    for p, i, n, fo, k, te, z, par in c.execute(
            "select l.page_path, l.layer_id, coalesce(l.name, ''), l.folder, v.v_layer_kind, l.tone_enabled, l.z_global, l.parent_id "
            "from layers l join v_layer_kind v using (page_path, layer_id) join pages p using (page_path) "
            "where p.format = 'clip'").fetchall():
        L[p][i] = dict(name=n, folder=bool(fo), kind=k, tone=bool(te), z=z, parent=par)
    kf = {(p, i): e for p, i, e in c.execute("select page_path, layer_id, error from koma_frames").fetchall()}
    ex = exclusions.load()
    keep, drop = [], collections.Counter()
    for p in sorted(pages):
        if p in ex:
            drop["1 恒久除外"] += 1; continue
        if p not in L:
            drop["2 構造 DB に層が無い"] += 1; continue
        keep.append(p)
    print(f"    `.clip` の頁 {len(pages):,} → **{len(keep):,}**: " + " / ".join(f"{k} {v}" for k, v in sorted(drop.items())))
    ks = set(keep)
    av = {(r["page_path"], int(r["layer_id"])): r["a_verdict_v12"]
          for r in csv.DictReader(open(AV12, encoding="utf-8")) if r["page_path"] in ks}
    pix = {}
    for r in csv.DictReader(open(PIX, encoding="utf-8")):
        if r["page_path"] in ks:
            pix[(r["page_path"], int(r["layer_id"]))] = r
    qrf = {(r["page_path"], int(r["layer_id"])): r["cls"] for r in csv.DictReader(open(QRF, encoding="utf-8"))}

    def npx(p, i):
        r = pix.get((p, i))
        return int(r["n_px_a_gt0"]) if r and r["render_status"] == "描いた" and r["n_px_a_gt0"] not in ("", None) else 0

    rows = []
    for p in keep:
        for i, x in sorted(L[p].items(), key=lambda t: (t[1]["z"] is None, t[1]["z"] or 0, t[0])):
            m = norm(x["name"])
            rv = x["kind"] in ("raster", "vector") and not x["folder"]
            if x["kind"] == "frame_folder":
                role = "koma_folder"
            elif x["folder"]:
                continue
            elif x["kind"] == "mask_fill" and not x["tone"]:
                role = "fill_layer"
            elif x["tone"]:
                role = "tone_layer"
            elif (p, i) in qrf:
                role = "koma_raster_name_guess"
            elif rv and "線画" in m and ("ベタ" in m or "べた" in m):
                role = "line_and_fill_name_guess"
            elif rv and INK.search(m) and not NOT_INK.search(m):
                role = "ink_fill_name_guess"
            elif rv and name_rule(x["name"]) == "清書" and npx(p, i) > 0:
                role = "line_name_guess"
            else:
                continue
            r = pix.get((p, i))
            rows.append(dict(page_path=p, work=pages[p]["work"], year_tag=pages[p]["year"], layer_id=i, z_global=x["z"],
                             parent_id=x["parent"], role=role, v_layer_kind=x["kind"], tone_enabled=int(x["tone"]),
                             koma_frames_row=int((p, i) in kf) if role == "koma_folder" else "",
                             koma_frames_error=int(bool(kf.get((p, i)))) if role == "koma_folder" and (p, i) in kf else "",
                             q_raster_frame_cls=qrf.get((p, i), ""),
                             n_px_a_gt0=npx(p, i) if r else "", self_shown=r["self_shown"] if r else "",
                             ancestors_shown=r["ancestors_shown"] if r else "", a_verdict_v12=av.get((p, i), "")))
    cnt = collections.Counter(r["role"] for r in rows)
    pg = collections.defaultdict(set)
    for r in rows:
        pg[r["role"]].add(r["page_path"])
    print("    役ごと(層 / 頁 / a v12 で template_excluded = 門を掛けていたら外れた数):")
    for k in ("koma_folder", "koma_raster_name_guess", "fill_layer", "tone_layer", "ink_fill_name_guess",
              "line_and_fill_name_guess", "line_name_guess"):
        print(f"      {k:26s} {cnt[k]:7,} / {len(pg[k]):5,} / {sum(r['role'] == k and r['a_verdict_v12'] == 'template_excluded' for r in rows):7,}")
    kfo = [r for r in rows if r["role"] == "koma_folder"]
    print(f"    koma_folder のうち koma_frames に行が在る {sum(r['koma_frames_row'] == 1 for r in kfo):,}"
          f"(うち error の印 {sum(r['koma_frames_error'] == 1 for r in kfo):,})/ 行が無い {sum(r['koma_frames_row'] == 0 for r in kfo):,}")
    ps = collections.Counter()
    for p in keep:
        has = {k for k in pg if p in pg[k]}
        ko = "コマ枠フォルダー" if "koma_folder" in has else "ラスタの名前の候補だけ" if "koma_raster_name_guess" in has else "コマの層なし"
        ps[ko] += 1
    print("    頁のコマの手掛かり: " + " / ".join(f"{k} {v:,}" for k, v in ps.most_common()))
    os.makedirs(OUTD, exist_ok=True)
    out = os.path.join(OUTD, "panel_cut_layers_20261203.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"    → data/census_full/panel_cut/panel_cut_layers_20261203.csv({len(rows):,} 行、非公開)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
