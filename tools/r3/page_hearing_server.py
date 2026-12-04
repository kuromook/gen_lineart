#!/usr/bin/env python3
"""R3 段1 の聞き取り画面(頁ごとに層を並べ、層ごとに 下絵/線画/どちらでもない/分からない)。

tools/ui/interview_server.py と同じ約束: 答えは JSONL に追記だけ、絵は --image-root の中だけ、
既定は 127.0.0.1、--lan で 0.0.0.0(LAN の端末から。インターネットには出さない)。
使い方: ./venv/bin/python tools/r3/page_hearing_server.py <questions_r3.json> --image-root data/census \
          --answers <out.jsonl> [--lan] [--port 8765]
"""
import argparse
import json
import socket
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
HTML = HERE / "page_hearing.html"
TYPES = {".png": "image/png", ".jpg": "image/jpeg"}


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.168.1.1", 9))
        return s.getsockname()[0]
    except OSError:
        return "?"
    finally:
        s.close()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lan", action="store_true")
    a = ap.parse_args()
    spec = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    root = Path(a.image_root).resolve()
    out = Path(a.answers).resolve()
    lock = threading.Lock()
    ids, vals = set(), {c["value"] for c in spec["choices"]}
    pq = spec.get("page_question")  # 頁ごとの問い(R3c から。無い便もある)
    pq_vals = {c["value"] for c in pq["choices"]} if pq else set()
    for pg in spec["pages"]:
        ids.add(pg["id"] + ":page")
        if pq:
            ids.add(pg["id"] + ":" + pq["suffix"])
        for k in ("page_fit", "page"):
            assert (root / pg[k]).is_file(), pg[k]
        for ly in pg["layers"]:
            ids.add(ly["id"])
            for k in ("thumb", "frame_thumb", "layer", "frame"):
                assert (root / ly[k]).is_file(), ly[k]
    blob = json.dumps(spec, ensure_ascii=False).replace("</", "<\\/")
    page = HTML.read_text(encoding="utf-8").replace("/*__SPEC__*/null", blob)
    page = page.replace("<title>聞き取り</title>", "<title>%s</title>" % spec["page_title"]).encode("utf-8")

    def read_rows():
        if not out.exists():
            return []
        with out.open(encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, body, ctype, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if path == "/api/answers":
                with lock:
                    rows = read_rows()
                return self.send(200, json.dumps(rows, ensure_ascii=False).encode(), "application/json")
            if path.startswith("/img/"):
                p = (root / path[5:]).resolve()
                if root not in p.parents or not p.is_file():
                    return self.send(403, b"forbidden", "text/plain")
                return self.send(200, p.read_bytes(), TYPES.get(p.suffix.lower(), "application/octet-stream"), cache=True)
            return self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self.send(404, b"not found", "text/plain")
            try:
                row = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                assert row.get("interview_id") == spec["interview_id"]
                assert row.get("item_id") in ids
                if row["item_id"].endswith(":page"):
                    pass
                elif pq and row["item_id"].endswith(":" + pq["suffix"]):
                    assert row.get("value") in pq_vals
                else:
                    assert row.get("value") in vals
            except Exception:
                return self.send(400, b"bad answer row", "text/plain")
            row["received_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            row["client"] = self.client_address[0]
            with lock, out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return self.send(200, b"{}", "application/json")

    host = "0.0.0.0" if a.lan else "127.0.0.1"
    srv = ThreadingHTTPServer((host, a.port), H)
    nl = sum(len(p["layers"]) for p in spec["pages"])
    print("聞き取り: %s / 頁 %d / 層 %d / 既にある答えの行 %d" % (spec["interview_id"], len(spec["pages"]), nl, len(read_rows())))
    print("答えの置き場(追記だけ): %s" % out)
    if a.lan:
        print("**LAN に開いています**(0.0.0.0:%d)。http://%s:%d/ 。インターネットには出さないこと" % (a.port, lan_ip(), a.port))
    srv.serve_forever()


if __name__ == "__main__":
    main()
