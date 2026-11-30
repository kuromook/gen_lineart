# -*- coding: utf-8 -*-
"""登録 R2(config/prereg_r2_name_ngram_3class_20261117.md、追補1〜5)の採点。

便ごとに: 答え(interview_server の jsonl)を追補1 の写し方で段に写し、census が作った
役割の表 v3 と同じ列の行(層名 | 祖先 …)に凍らせたモデルを当てる。門を当て直して外した数を印字する。
腕 A0 / A1 / A2 / A4、記録 A5、NC1・NC2、IC2。読む条件(便R4 を除き 40行・各段 8行)に
届かなければ判定保留と印字し、C1・C2 は判定しない。層名は印字しない。
使い方: R1_MERGE=1 ./venv/bin/python tools/r2_score.py
"""
import collections, csv, io, json, os, pickle, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import r1_stage_predictor as R  # noqa: E402

PKL = "results/r2/a4_frozen_20261117.pkl"
PKL_SHA = "340f6b473f70bb09"
CEN = "../lineart-census/data/census_full/"
AV12, AV7 = CEN + "a_verdict_v12_20261126.csv", CEN + "a_verdict_v7_20261116.csv"
BATCHES = [  # (名前, 役割の行, 答え, interview_id, 問いの id の頭, 判定に使うか)
    ("便R2a", "data/census/r2a_stage_v2_20261128/r2a_stage_role_v3_rows_20261129.csv",
     "data/census/r2a_stage_v2_20261128/r2a_answers.jsonl", "r2a_stage_20261129", "r2a", True),
    ("便R2b", "data/census/r2b_stage_20261129/r2b_stage_role_v3_rows_v2_20261129.csv",
     "data/census/r2b_stage_20261129/r2b_answers.jsonl", "r2b_stage_20261129", "r2b", True),
    ("便R2c", "data/census/r2c_stage_20261129/r2c_stage_role_v3_rows_20261129.csv",
     "data/census/r2c_stage_20261129/r2c_answers.jsonl", "r2c_stage_20261129", "r2c", True),
    # 追補2: 便R4 は答えを見た後に入れた(A2 の点は事前に計算できた)。名前を付けた記録だけ
    ("便R4", "data/census/r4_film_nashi_role_v3_rows_20261129.csv",
     "data/census/r4_film_nashi_images_20261120/r4_answers.jsonl", "r4_film_nashi_stage_20261120", "r4", False),
]
MAP = {"atari": "あたり+下絵", "shitae": "あたり+下絵", "line": "清書", "__none__": "段ではない"}
NOCLUE = re.compile(r"^((レイヤー|Layer|layer)\s*\d+|\d.*)$")


def answers(path, iid):
    last = {}
    for l in io.open(path, encoding="utf-8"):
        d = json.loads(l)
        if d["interview_id"] == iid:
            last[d["item_id"]] = d
    return last


def stage_of(d, drop, bname):
    v, c = d["value"], d.get("comment") or ""
    if v == "__none__" or (v in MAP and R.is3d_line(c)):
        return "段ではない"
    if v in MAP:
        return MAP[v]
    drop["%s 分からない・空・語彙の外(%s)" % (bname, v)] += 1
    return None


def main():
    if not R.MERGE:
        print("R1_MERGE=1 で走らせる(3つの段)")
        return 1
    s = R.sha(PKL)
    print("IC2: 凍らせたモデル sha256 %s(記録 %s)→ %s" % (s, PKL_SHA, "一致" if s == PKL_SHA else "**不一致。止める**"))
    if s != PKL_SHA:
        return 1
    B = pickle.load(open(PKL, "rb"))
    train_units = set(B["train_units"]); train_keys = {tuple(k) for k in B["train_keys"]}
    _, excl = R.load()
    av12 = {(r["page_path"], r["layer_id"]): r["a_verdict_v12"] for r in csv.DictReader(io.open(AV12, encoding="utf-8"))}
    av7 = {(r["page_path"], r["layer_id"]): r["a_verdict_v7"] for r in csv.DictReader(io.open(AV7, encoding="utf-8"))}
    # 凍結の train_units は split_unit(r1_stage_predictor の unit)。作品フォルダーの名でも同じ集合で門を当てる
    print("学習の split_unit %d" % len(train_units))

    ev, drop = [], collections.Counter()
    for bname, rows_p, ans_p, iid, pfx, judged in BATCHES:
        print("\n[%s] 行 %s sha256 %s / 答え %s sha256 %s" % (bname, rows_p, R.sha(rows_p), ans_p, R.sha(ans_p)))
        ans = answers(ans_p, iid)
        for t in csv.DictReader(io.open(rows_p, encoding="utf-8")):
            k = (t["page_path"], t["layer_id"])
            if t["page_path"] in excl:
                drop[bname + " 門: 恒久除外の頁"] += 1; continue
            if av12.get(k) == "template_excluded":
                drop[bname + " 門: a v12 template_excluded"] += 1; continue
            if t["empty_c"] == "1":
                drop[bname + " 門: empty_c=1"] += 1; continue
            if t["work_dir"] in train_units or t["split_unit"] in train_units:
                drop[bname + " 門: 学習の作品フォルダー / 同じ split_unit"] += 1; continue
            if k in train_keys:
                drop[bname + " 門: 学習の行そのもの"] += 1; continue
            if av7.get(k) == "template_excluded":
                drop[bname + " 並べて: a v7 なら外れる(主の門 v12 では残す)"] += 1
            if t["v_layer_kind"] != "raster":
                drop[bname + " 門: raster でない(追補6)"] += 1; continue
            d = ans.get("%s_%02d" % (pfx, int(t["row"])))
            if d is None:
                drop[bname + " 答えが無い"] += 1; continue
            st = stage_of(d, drop, bname)
            if st is None:
                continue
            ev.append({"key": k, "t": t, "stage": st, "unit": t["work_dir"], "batch": bname, "judged": judged,
                       "src": t.get("pixel_source", ""), "noclue": bool(NOCLUE.match((t["name"] or "").strip()))})
    print("\n外した・数えた(理由別):")
    for k2, v in sorted(drop.items()):
        print("   %3d  %s" % (v, k2))
    for b in [x[0] for x in BATCHES]:
        print("評価の行 %s: %d / 段 %s" % (b, sum(r["batch"] == b for r in ev),
                                       dict(collections.Counter(r["stage"] for r in ev if r["batch"] == b))))

    y = [r["stage"] for r in ev]
    pred = collections.OrderedDict()
    pred["A0 学習の多数派"] = [B["a0_majority"]] * len(ev)
    pred["A1 名前の当て方"] = [R.M(r["t"]["name_rule"]) for r in ev]
    pred["A2 名前+学習の多数派"] = [R.M(r["t"]["name_rule"]) if r["t"]["name_rule"] != "なし" else B["a2_fill"] for r in ev]
    pred["A4 本命(凍らせたモデル)"] = list(B["a4"].predict(B["a4_feats"].X(ev)))
    pred["A5 記録だけ"] = list(B["a5"].predict(B["a5_feats"].X(ev)))
    pred["NC1 段を並べ替えた学習"] = list(B["nc1"].predict(B["a4_feats"].X(ev)))
    yrs = B["nc2_years"]
    fp = np.nan_to_num(np.array([[R.fnum(r["t"]["canvas_px_w"]), R.fnum(r["t"]["canvas_px_h"]), R.fnum(r["t"]["n_leaf_layers"])]
                                 + [1.0 if r["t"]["year_label"] == yy else 0.0 for yy in yrs] for r in ev]), nan=-1.0)
    pred["NC2 大きさ・層の数・年代札"] = list(B["nc2"].predict(fp))
    hits = {a: [p == s for p, s in zip(v, y)] for a, v in pred.items()}
    A4, A2, A1 = "A4 本命(凍らせたモデル)", "A2 名前+学習の多数派", "A1 名前の当て方"

    def line(sel, label):
        n = len(sel)
        cells = []
        for a in pred:
            h = sum(hits[a][i] for i in sel)
            cells.append("%s %d/%d%s" % (a.split()[0], h, n, " (%.4f)" % (h / n) if n else ""))
        print("   %-34s %s" % (label, " | ".join(cells)))

    def stage_table(sel, a):
        ys = [y[i] for i in sel]; ps = [pred[a][i] for i in sel]
        return R.per_stage(ps, [{"stage": v} for v in ys])

    def report(sel, title):
        print("\n==== %s(%d 行)====" % (title, len(sel)))
        line(sel, "全行")
        print("  脇の行(追補5。並べるだけ):")
        line([i for i in sel if ev[i]["src"] == "stage"], "v3 に在る行(pixel_source=stage)")
        line([i for i in sel if ev[i]["src"] != "stage"], "v3 の外の行(画素は全頁の表)")
        print("  便ごと:")
        for b in sorted({ev[i]["batch"] for i in sel}):
            line([i for i in sel if ev[i]["batch"] == b], b)
        print("  名前の当て方で(層。重みは母集団と違う):")
        for nr in ("清書", "下絵", "なし"):
            line([i for i in sel if ev[i]["t"]["name_rule"] == nr], "name_rule=%s" % nr)
        line([i for i in sel if ev[i]["t"]["name_rule"] != "なし"], "名前の当て方が何か言う行")
        line([i for i in sel if ev[i]["noclue"]], "名前に手がかりの無い層(読む前に決めた層)")
        print("  段ごと(作者の段):")
        for st in R.ORDER:
            line([i for i in sel if y[i] == st], "作者=%s" % st)
        for a in (A4, A2, A1):
            print("  段ごとの的中(その段と言った行の当たり)/ 取りこぼし —— %s" % a)
            for x in stage_table(sel, a):
                print("     " + x)
        units = sorted({ev[i]["unit"] for i in sel})
        print("  作品フォルダーごと(%d):" % len(units))
        for u in units:
            line([i for i in sel if ev[i]["unit"] == u], "作品 #%d" % units.index(u))
        print("  年代札ごと:")
        for yl in sorted({ev[i]["t"]["year_label"] for i in sel}):
            line([i for i in sel if ev[i]["t"]["year_label"] == yl], yl)
        w, l, p = R.sign_p([hits[A4][i] for i in sel], [hits[A2][i] for i in sel])
        say = [i for i in sel if ev[i]["t"]["name_rule"] != "なし"]
        print("  A4 対 A2: A4 だけ当たり %d / A2 だけ %d / 片側符号検定 p %.4f" % (w, l, p))
        print("  名前の当て方が何か言う行(%d): A4 %d / A1 %d" % (len(say), sum(hits[A4][i] for i in say), sum(hits[A1][i] for i in say)))
        return w, l, p, say

    allr = list(range(len(ev)))
    J = [i for i in allr if ev[i]["judged"]]
    names = "+".join(b for b, *_ , j in BATCHES if j)
    w, l, p, say = report(J, "判定の行: " + names + "(便R4 を除く。追補2)")
    cnt = collections.Counter(y[i] for i in J)
    ok = len(J) >= 40 and all(cnt.get(st, 0) >= 8 for st in R.ORDER)
    print("\n読む条件(便R4 を除き 40行以上・各段 8行以上): 行 %d / 段 %s → %s" % (
        len(J), {st: cnt.get(st, 0) for st in R.ORDER}, "届いた。C1・C2 を読む" if ok else "**届かない → 判定保留**(C1・C2 は判定しない)"))
    if ok:
        h4, h2 = sum(hits[A4][i] for i in J), sum(hits[A2][i] for i in J)
        a1ok = sum(hits[A4][i] for i in say) >= sum(hits[A1][i] for i in say)
        c1 = h4 > h2 and p < 0.05 and a1ok
        print("C1: A4 %d > A2 %d ? %s / 符号検定 p %.4f < 0.05 ? %s / 何か言う行で A4 ≥ A1 ? %s → **C1 %s**" % (
            h4, h2, h4 > h2, p, p < 0.05, a1ok, "通る" if c1 else "落ちる"))
        ab = [i for i in J if y[i] == "あたり+下絵"]
        miss = sum(pred[A4][i] != "あたり+下絵" for i in ab) / len(ab)
        said = [i for i in J if pred[A4][i] == "あたり+下絵"]
        prec = sum(y[i] == "あたり+下絵" for i in said) / len(said) if said else float("nan")
        c2 = miss <= 0.30 and prec >= 0.70
        print("C2: A4 の あたり+下絵 取りこぼし %.4f ≤ 0.30 ? %s / 的中(あたり+下絵 と言った行の当たり、R1b の器具と同じ定義)%.4f ≥ 0.70 ? %s → **C2 %s**" % (
            miss, miss <= 0.30, prec, prec >= 0.70, "通る" if c2 else "落ちる"))
    report(allr, "記録: " + names + " + 便R4(R4 は答えを見た後に入れた。A2 の点は事前に計算できた。判定に使わない)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
