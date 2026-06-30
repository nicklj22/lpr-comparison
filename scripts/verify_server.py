"""Local HTTP server for fast LPRNet label verification.

Replaces the slow workflow of editing data/lpr_crops/verify_overrides.csv by
hand. Run this from the repo root, then open the URL it prints. Each card now
has an editable input + OK / DROP / RESET buttons that talk to this server.

    python scripts/verify_server.py
        -> [verify-server] http://127.0.0.1:8765/verify_index.html

Per card:
    OK    write input field text as the corrected_label (replace if exists)
    DROP  write empty corrected_label (row is excluded from training)
    RESET remove this filename from verify_overrides.csv

verify_overrides.csv format is unchanged, so build_dataset.py needs no changes.
After a session, re-run `python -m src.lprnet_data.build_dataset` to rebuild.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
TRAIN_OVERRIDES_CSV = LPR_CROPS / "verify_overrides.csv"
TEST_OVERRIDES_CSV = LPR_CROPS / "verify_test_overrides.csv"

# Bound at startup from --test; defaults to the training-label overrides so the
# existing workflow is unchanged.
OVERRIDES_CSV = TRAIN_OVERRIDES_CSV

TNKB_RE = re.compile(r"^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$")
WRITE_LOCK = threading.Lock()


def load_overrides() -> dict[str, str]:
    if not OVERRIDES_CSV.exists():
        return {}
    with OVERRIDES_CSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return {r["filename"]: r.get("corrected_label", "") for r in reader if r.get("filename")}


def save_overrides(d: dict[str, str]) -> None:
    tmp = OVERRIDES_CSV.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "corrected_label"])
        for fname in sorted(d.keys()):
            w.writerow([fname, d[fname]])
    tmp.replace(OVERRIDES_CSV)


def upsert_override(filename: str, label: str) -> None:
    with WRITE_LOCK:
        d = load_overrides()
        d[filename] = label
        save_overrides(d)


def remove_override(filename: str) -> None:
    with WRITE_LOCK:
        d = load_overrides()
        if filename in d:
            del d[filename]
            save_overrides(d)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(LPR_CROPS), **kw)

    def log_message(self, fmt, *args):
        sys.stderr.write("[verify-server] %s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, payload) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except json.JSONDecodeError:
            return None

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path.startswith("/api/status"):
            self._send_json(200, {"overrides": load_overrides()})
            return
        super().do_GET()

    def do_POST(self):
        body = self._read_json()
        if body is None:
            self._send_json(400, {"error": "bad json"})
            return
        fname = (body.get("filename") or "").strip()
        if not fname or "/" in fname or "\\" in fname or fname.startswith("."):
            self._send_json(400, {"error": "bad filename"})
            return

        if self.path == "/api/save":
            label = (body.get("corrected_label") or "").strip().upper()
            warn = None if (not label or TNKB_RE.match(label)) else "label does not match TNKB pattern"
            upsert_override(fname, label)
            self._send_json(200, {"ok": True, "label": label, "warn": warn})
            return

        if self.path == "/api/drop":
            upsert_override(fname, "")
            self._send_json(200, {"ok": True, "dropped": True})
            return

        if self.path == "/api/clear":
            remove_override(fname)
            self._send_json(200, {"ok": True, "cleared": True})
            return

        self._send_json(404, {"error": "unknown endpoint"})


def main() -> None:
    global OVERRIDES_CSV
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--test",
        action="store_true",
        help="serve the e2e_eval test answer key — writes to verify_test_overrides.csv "
        "and opens verify_test_index.html (use with verify_helper.py --test)",
    )
    args = p.parse_args()

    OVERRIDES_CSV = TEST_OVERRIDES_CSV if args.test else TRAIN_OVERRIDES_CSV
    index_page = "verify_test_index.html" if args.test else "verify_index.html"

    if not LPR_CROPS.exists():
        raise SystemExit(f"missing {LPR_CROPS} - run from repo root")
    if not OVERRIDES_CSV.exists():
        OVERRIDES_CSV.write_text("filename,corrected_label\n", encoding="utf-8")

    HTTPServer.allow_reuse_address = True
    server = HTTPServer((args.host, args.port), Handler)
    print(f"[verify-server] {'TEST answer-key mode' if args.test else 'training-label mode'}")
    print(f"[verify-server] http://{args.host}:{args.port}/{index_page}")
    print(f"[verify-server] writes to {OVERRIDES_CSV}")
    print(f"[verify-server] Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[verify-server] stopped")


if __name__ == "__main__":
    main()
