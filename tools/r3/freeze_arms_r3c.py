# -*- coding: utf-8 -*-
"""R3c: 腕 B0・B2・B2k・M1 の予測を、新しい20頁の作者の答えの前に凍らせる(登録 config/prereg_r3c_page_sets_learned_20261204.md)。

B0  = 対 v6 の line_ids / sketch_ids
B2  = 下絵: sketch set の下で祖先に資料の無い候補。sketch set の候補が無い頁は name_rule=下絵 / 線画: B0 の線画(段2 と同じ)
B2k = B2 から、名前に「描き文字」を含む層を下絵から外す(線画は B2 のまま)
M1  = 多項ロジスティック回帰(下絵 / 線画 / なし)。学ぶのは段1・段2 の30頁の作者の答えだけ(分からない は外す)
      特徴は census の構造の列だけ(名前の文字・墨の濃さは入れない)。正則化 C は作品フォルダーで分けた交差検証の対数損失で決める
入力: data/census/r3c_20261204/(新しい20頁の層の表。答え・鍵は読まない)、段1 の層の表 v3 と答え、段2 の層の表と答え
出力: data/census/r3c_20261204/r3c_arms_frozen_20261204.csv と M1 の係数 r3c_m1_model_20261204.json、sha256 を印字(登録に写す)
使い方: ./venv/bin/python tools/r3/freeze_arms_r3c.py
"""
import collections, csv, hashlib, io, json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

C3 = "data/census/r3c_20261204"
NEW = C3 + "/r3c_layers_20261204.csv"
TRAIN = [
    ("data/census/r3_stage1_20261130/r3_stage1_pages_20261130.csv", C3 + "/r3_stage1_layers_v3_20261204.csv",
     ["data/census/r3_stage1_20261130/r3_answers.jsonl"]),
    ("data/census/r3_stage2_20261201/r3_stage2_pages_20261201.csv", "data/census/r3_stage2_20261201/r3_stage2_layers_20261201.csv",
     ["data/census/r3_stage2_20261201/r3_s2b1_answers.jsonl", "data/census/r3_stage2_20261201/r3_s2b2_answers.jsonl"]),
]
OUT = C3 + "/r3c_arms_frozen_20261204.csv"
MODEL = C3 + "/r3c_m1_model_20261204.json"
CLASSES = ["下絵", "線画", "なし"]
SORTED = sorted(CLASSES)
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]  # 選んだ値が端なら印字で分かる
FEATS = ["under_sketch_set", "ancestor_has_shiryou", "hidden", "name_下絵", "name_清書", "vector",
         "area_rank", "area_frac", "z_rank", "b0_line"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def cands(path):
    rows = [r for r in csv.DictReader(io.open(path, encoding="utf-8")) if r["candidate"] == "1"]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["page_id"]].append(r)
    return by


def feats(C):
    """1頁の候補の層 → 特徴の行列(頁の中の順位・割合は候補の中で)"""
    n = len(C)
    area = np.array([float(r["n_px_a_gt0"]) for r in C])
    z = np.array([float(r["z_global"]) for r in C])
    ar = area.argsort().argsort() / max(n - 1, 1)  # 0 = 最小、1 = 最大
    zr = z.argsort().argsort() / max(n - 1, 1)     # 0 = 最下、1 = 最上
    X = []
    for i, r in enumerate(C):
        X.append([
            r["under_sketch_set"] == "1", r["ancestor_has_shiryou"] == "1",
            not (r["self_shown"] == "1" and r["ancestors_shown"] == "1"),
            r["name_rule"] == "下絵", r["name_rule"] == "清書", r["v_layer_kind"] == "vector",
            ar[i], area[i] / area.max() if area.max() > 0 else 0.0, zr[i], r["in_v6_line_ids"] == "1",
        ])
    return np.array(X, dtype=float)


def rules(C):
    has_ss = any(r["under_sketch_set"] == "1" for r in C)
    out = []
    for r in C:
        b0 = "線画" if r["in_v6_line_ids"] == "1" else "下絵" if r["in_v6_sketch_ids"] == "1" else "なし"
        b1 = {"下絵": "下絵", "清書": "線画"}.get(r["name_rule"], "なし")
        if b0 == "線画":
            b2 = "線画"
        elif has_ss:
            b2 = "下絵" if (r["under_sketch_set"] == "1" and r["ancestor_has_shiryou"] != "1") else "なし"
        else:
            b2 = "下絵" if b1 == "下絵" else "なし"
        b2k = "なし" if (b2 == "下絵" and "描き文字" in r["layer_name"]) else b2
        out.append((b0, b2, b2k, "sketch set" if has_ss else "name_rule"))
    return out


def main():
    X, y, g, drop = [], [], [], collections.Counter()
    for pages, layers, answers in TRAIN:
        work = {r["page_id"]: r["work_id"] for r in csv.DictReader(io.open(pages, encoding="utf-8"))}
        last = {}
        for a in answers:
            for l in open(a, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l)
                    last[r["item_id"]] = r["value"]
        for pid, C in sorted(cands(layers).items()):
            F = feats(C)
            for i, r in enumerate(C):
                v = last["%s:L%s" % (pid, r["layer_id"])]
                if v == "__unknown__":
                    drop["学ぶ材料: 分からない(外す)"] += 1
                    continue
                X.append(F[i])
                y.append({"sketch": "下絵", "line": "線画"}.get(v, "なし"))
                g.append(work[pid])
    X, y, g = np.array(X), np.array(y), np.array(g)
    print("学ぶ材料: %d 層・%d 作品フォルダー・%s" % (len(y), len(set(g)), dict(collections.Counter(y))))
    for k, v in drop.items():
        print("  外した:", k, v)
    groups = sorted(set(g))
    cv = {}
    for c in CS:
        P = np.zeros((len(y), 3))
        for w in groups:
            te = g == w
            m = LogisticRegression(C=c, max_iter=5000, class_weight="balanced").fit(X[~te], y[~te])
            P[te] = m.predict_proba(X[te])[:, [list(m.classes_).index(k) for k in SORTED]]
        cv[c] = log_loss(y, P, labels=SORTED)  # 列は名前の順(log_loss の前提。1回目の走行はここを誤った)
        print("  交差検証(作品フォルダーを1つずつ外す)C = %-5s 対数損失 %.4f" % (c, cv[c]))
    best = min(CS, key=lambda c: (cv[c], c))
    m = LogisticRegression(C=best, max_iter=5000, class_weight="balanced").fit(X, y)
    order = [list(m.classes_).index(k) for k in CLASSES]
    print("選んだ C = %s%s" % (best, "(格子の端)" if best in (CS[0], CS[-1]) else ""))
    json.dump({"classes": CLASSES, "features": FEATS, "C": best, "cv_logloss": cv,
               "coef": m.coef_[order].tolist(), "intercept": m.intercept_[order].tolist(),
               "class_weight": "balanced", "n_train": int(len(y))},
              open(MODEL, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    out = []
    for pid, C in sorted(cands(NEW).items()):
        P = m.predict_proba(feats(C))[:, order]
        for r, (b0, b2, b2k, src), p in zip(C, rules(C), P):
            out.append({"page_id": pid, "layer_id": r["layer_id"], "B0": b0, "B2": b2, "B2k": b2k,
                        "M1": CLASSES[int(p.argmax())], "M1_p_sketch": "%.4f" % p[0], "M1_p_line": "%.4f" % p[1],
                        "M1_p_none": "%.4f" % p[2], "b2_source": src})
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("新しい層の表 sha256", sha(NEW))
    print("M1 の係数", MODEL, "sha256", sha(MODEL))
    print("凍らせた予測", OUT, len(out), "行", len({o["page_id"] for o in out}), "頁 sha256", sha(OUT))
    for arm in ("B0", "B2", "B2k", "M1"):
        print("  %-3s %s" % (arm, dict(collections.Counter(o[arm] for o in out))))
    print("  頁ごと M1 の下絵の層の数:", dict(collections.Counter(o["page_id"] for o in out if o["M1"] == "下絵")))


if __name__ == "__main__":
    main()
