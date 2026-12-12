"""面の表 v1 に census の中身が同じ頁 v2 の keep を印として足した版 v1b(PC16 追補3)。v1 は書き換えない。"""
import os, json, csv, hashlib, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V1 = os.path.join(ROOT, "data/pc16/face_table_v1_20261210.jsonl")
V2 = os.path.join(ROOT, "../lineart-census/data/census_full/content_same_pages_v2_20261212.csv")
OUT = os.path.join(ROOT, "data/pc16/face_table_v1b_20261212.jsonl")


def state(r):
    if r is None: return "表に無い"
    if r["keep"] == "" and r["kept_by"] == "": return "組の外"
    return {"1": "keep=1", "0": "keep=0", "": "保留"}[r["keep"]]


def main():
    v2 = {r["page_path"]: r for r in csv.DictReader(open(V2, encoding="utf-8"))}
    n = collections.Counter(); faces_old = collections.Counter(); chk = collections.Counter(); pages = {}
    with open(OUT, "w") as fo:
        for l in open(V1):
            f = json.loads(l); r = v2.get(f["page_path"]); s = state(r)
            f["content_same_v2_keep"] = s; f["content_same_v2_kept_by"] = r["kept_by"] if r else None
            fo.write(json.dumps(f, ensure_ascii=False) + "\n")
            n[s] += 1; pages[f["page_path"]] = s
            faces_old["暫定で外す(古い方)" if (f.get("same_content_role") or "").startswith("older") else "暫定で残す"] += 1
            if f.get("author_check"): chk[s] += 1
    print("面 計", sum(n.values()), "/ 頁", len(pages))
    print("暫定(PC の形):", dict(faces_old))
    print("v2 面:", dict(n), "/ 頁:", dict(collections.Counter(pages.values())))
    print("v2 で外す(keep=0)面", n["keep=0"], "/ 保留を除いた数(keep=0 も除く)", sum(n.values()) - n["keep=0"] - n["保留"])
    print("作者の目視 20面の頁:", dict(chk))
    print("sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
