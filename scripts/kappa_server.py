"""Local HTTP server for fast Cohen's-kappa plate re-counting.

Web version of the manual "open the PDF, type counts into the CSV" workflow,
in the same spirit as verify_server.py. Run from the repo root, open the URL,
and click a count for each image. Each click writes straight into
data/audits/kappa_sample/kappa_template.csv (the n_plates_reannotated column),
so afterwards you just run:

    python -m src.audit.kappa_audit --score

Per card:
    [0][1][2][3][4][5]  quick-set the plate count (saves immediately)
    number box          type any count (e.g. 7) + Enter
    CLEAR               blank the cell (counts as not-yet-done)

The image order and row order match kappa_template.csv exactly, and the number
badge on each card is the CSV row, so this is interchangeable with the PDF
contact sheet / hand-editing the CSV.

    python scripts/kappa_server.py
        -> [kappa-server] http://127.0.0.1:8766/kappa_index.html
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KAPPA_DIR = REPO_ROOT / "data" / "audits" / "kappa_sample"
TEMPLATE_CSV = KAPPA_DIR / "kappa_template.csv"
INDEX_HTML = KAPPA_DIR / "kappa_index.html"

WRITE_LOCK = threading.Lock()


def load_rows() -> list[tuple[str, str]]:
    """Ordered (filename, count_str) from the template CSV."""
    if not TEMPLATE_CSV.exists():
        return []
    out: list[tuple[str, str]] = []
    with TEMPLATE_CSV.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            fn = (r.get("filename") or "").strip()
            if fn:
                out.append((fn, (r.get("n_plates_reannotated") or "").strip()))
    return out


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "n_plates_reannotated"])
        for fn, cnt in rows:
            w.writerow([fn, cnt])


class TemplateLocked(Exception):
    """kappa_template.csv could not be written (held by another process, e.g.
    open in Excel). Surfaced to the UI so the user can close it and retry."""


def save_rows(rows: list[tuple[str, str]]) -> None:
    """Atomic write via tmp+rename, retried for transient Windows locks
    (Defender / Search-Indexer scanning this freshly-populated dir can hold the
    target briefly -> os.replace raises WinError 5). The new data lands in the
    .tmp first and the real file is only ever replaced by an atomic rename, so a
    persistent lock (Excel) leaves the original intact -> never corrupts/loses a
    saved count. A persistent lock raises TemplateLocked for the UI to show."""
    tmp = TEMPLATE_CSV.with_suffix(".csv.tmp")
    _write_csv(tmp, rows)
    for attempt in range(8):
        try:
            os.replace(tmp, TEMPLATE_CSV)
            return
        except PermissionError:
            time.sleep(0.15 * (attempt + 1))
    raise TemplateLocked(
        f"could not write {TEMPLATE_CSV.name} - it is open in another program "
        "(Excel?). Close it and click again."
    )


def update_count(filename: str, count: str) -> bool:
    """Set n_plates_reannotated for one filename; preserves CSV order. Returns
    False if the filename is not in the template."""
    with WRITE_LOCK:
        rows = load_rows()
        found = False
        for i, (fn, _cnt) in enumerate(rows):
            if fn == filename:
                rows[i] = (fn, count)
                found = True
                break
        if found:
            save_rows(rows)
        return found


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(KAPPA_DIR), **kw)

    def log_message(self, fmt, *args):
        sys.stderr.write("[kappa-server] %s - %s\n" % (self.address_string(), fmt % args))

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send_json(self, status: int, payload) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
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

    def do_GET(self):
        if self.path.startswith("/api/items"):
            rows = load_rows()
            items = [
                {"idx": i + 1, "filename": fn, "count": cnt}
                for i, (fn, cnt) in enumerate(rows)
            ]
            filled = sum(1 for _, c in rows if c != "")
            self._send_json(200, {"items": items, "total": len(rows), "filled": filled})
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
            raw = str(body.get("count", "")).strip()
            if raw == "":
                count = ""
            else:
                try:
                    v = int(raw)
                    if v < 0:
                        raise ValueError
                    count = str(v)
                except ValueError:
                    self._send_json(400, {"error": "count must be a non-negative integer"})
                    return
            try:
                found = update_count(fname, count)
            except TemplateLocked as e:
                self._send_json(423, {"error": str(e)})
                return
            if not found:
                self._send_json(404, {"error": "unknown filename"})
                return
            rows = load_rows()
            filled = sum(1 for _, c in rows if c != "")
            self._send_json(200, {"ok": True, "count": count, "filled": filled, "total": len(rows)})
            return

        self._send_json(404, {"error": "unknown endpoint"})


INDEX_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>kappa plate re-count</title><style>
:root { color-scheme: dark; }
body { font-family: system-ui, sans-serif; margin: 1rem; background: #111; color: #ddd; }
h1 { font-size: 1.05rem; margin: 0 0 0.4rem 0; }
header { position: sticky; top: 0; background: #111; padding: 0.5rem 0; border-bottom: 1px solid #222; z-index: 10; }
header .row { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
.prog { font-size: 0.95rem; }
.prog b { color: #6c6; }
.bar { height: 6px; background: #222; border-radius: 3px; overflow: hidden; width: 220px; }
.bar > div { height: 100%; background: #2a5; width: 0%; transition: width 0.2s; }
button.ctl { padding: 0.25rem 0.6rem; font-size: 0.8rem; background: #2a2a2a; color: #eee; border: 1px solid #444; border-radius: 3px; cursor: pointer; }
button.ctl:hover { background: #333; border-color: #666; }
.legend { font-size: 0.75rem; color: #888; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 0.75rem; margin-top: 0.75rem; }
.card { background: #1c1c1c; padding: 0.5rem; border: 1px solid #333; border-radius: 4px; border-left-width: 4px; border-left-color: #444; }
.card.done { border-left-color: #2a5; background: #112418; }
.card .idx { font-size: 0.8rem; color: #fc0; font-weight: 700; }
.card .fname { font-size: 0.55rem; color: #555; word-break: break-all; }
.card img { width: 100%; height: 190px; object-fit: contain; background: #000; border-radius: 2px; margin: 0.3rem 0; cursor: zoom-in; }
.card .btns { display: flex; gap: 0.2rem; flex-wrap: wrap; }
.card .btns button { flex: 1 1 0; min-width: 30px; padding: 0.35rem 0; font-size: 0.9rem; background: #2a2a2a; color: #eee; border: 1px solid #444; border-radius: 3px; cursor: pointer; }
.card .btns button:hover { background: #333; border-color: #888; }
.card .btns button.sel { background: #2a5; border-color: #2a5; color: #fff; font-weight: 700; }
.card .row2 { display: flex; gap: 0.25rem; margin-top: 0.3rem; align-items: center; }
.card input.num { width: 64px; background: #000; color: #eee; border: 1px solid #444; border-radius: 3px; font-size: 0.9rem; text-align: center; padding: 0.3rem; }
.card .clr { padding: 0.3rem 0.5rem; font-size: 0.7rem; background: #2a2a2a; color: #bbb; border: 1px solid #444; border-radius: 3px; cursor: pointer; }
.card .clr:hover { border-color: #c55; color: #fbb; }
#overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.9); z-index: 100; align-items: center; justify-content: center; cursor: zoom-out; }
#overlay img { max-width: 95vw; max-height: 95vh; }
.hidden { display: none !important; }
</style></head><body>
<header>
  <h1>Cohen&#39;s &#954; &mdash; plate re-count <span class="legend">(count every visible plate; blurry/cropped still counts; save = green)</span></h1>
  <div class="row">
    <span class="prog"><b id="filled">0</b> / <span id="total">0</span> done</span>
    <div class="bar"><div id="barfill"></div></div>
    <button class="ctl" id="toggle">Show unfilled only</button>
    <button class="ctl" id="jump">Jump to first unfilled</button>
  </div>
</header>
<div class="grid" id="grid"></div>
<div id="overlay"><img id="ovimg" src=""></div>
<script>
let ITEMS = [], UNFILLED_ONLY = false;
const grid = document.getElementById('grid');
const overlay = document.getElementById('overlay'), ovimg = document.getElementById('ovimg');
overlay.onclick = () => overlay.style.display = 'none';

function setProgress(filled, total) {
  document.getElementById('filled').textContent = filled;
  document.getElementById('total').textContent = total;
  document.getElementById('barfill').style.width = total ? (100*filled/total) + '%' : '0%';
}

async function save(filename, count, card) {
  const r = await fetch('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({filename, count})});
  const j = await r.json();
  if (!r.ok) { alert(j.error || 'save failed'); return; }
  const it = ITEMS.find(x => x.filename === filename);
  if (it) it.count = j.count;
  paintCard(card, j.count);
  setProgress(j.filled, j.total);
  if (UNFILLED_ONLY && j.count !== '') card.classList.add('hidden');
}

function paintCard(card, count) {
  const done = count !== '' && count != null;
  card.classList.toggle('done', done);
  card.querySelectorAll('.btns button').forEach(b => b.classList.toggle('sel', b.dataset.v === String(count)));
  const num = card.querySelector('input.num');
  if (document.activeElement !== num) num.value = (count == null ? '' : count);
}

function makeCard(it) {
  const card = document.createElement('div');
  card.className = 'card';
  card.dataset.filename = it.filename;
  const quick = [0,1,2,3,4,5].map(v =>
    `<button data-v="${v}">${v}</button>`).join('');
  card.innerHTML =
    `<div class="idx">#${it.idx}</div>`
    + `<img loading="lazy" src="./${encodeURIComponent(it.filename)}">`
    + `<div class="btns">${quick}</div>`
    + `<div class="row2"><input class="num" type="number" min="0" placeholder="other"`
    + ` value="${it.count}"><button class="clr">CLEAR</button></div>`
    + `<div class="fname">${it.filename}</div>`;
  card.querySelector('img').onclick = () => { ovimg.src = './' + encodeURIComponent(it.filename); overlay.style.display = 'flex'; };
  card.querySelectorAll('.btns button').forEach(b => {
    b.onclick = () => save(it.filename, b.dataset.v, card);
  });
  const num = card.querySelector('input.num');
  num.onkeydown = e => { if (e.key === 'Enter') { num.blur(); } };
  num.onchange = () => save(it.filename, num.value.trim(), card);
  card.querySelector('.clr').onclick = () => save(it.filename, '', card);
  paintCard(card, it.count);
  return card;
}

function render() {
  grid.innerHTML = '';
  for (const it of ITEMS) {
    const card = makeCard(it);
    if (UNFILLED_ONLY && it.count !== '') card.classList.add('hidden');
    grid.appendChild(card);
  }
}

document.getElementById('toggle').onclick = (e) => {
  UNFILLED_ONLY = !UNFILLED_ONLY;
  e.target.textContent = UNFILLED_ONLY ? 'Show all' : 'Show unfilled only';
  grid.querySelectorAll('.card').forEach(c => {
    const it = ITEMS.find(x => x.filename === c.dataset.filename);
    c.classList.toggle('hidden', UNFILLED_ONLY && it && it.count !== '');
  });
};
document.getElementById('jump').onclick = () => {
  const next = [...grid.querySelectorAll('.card')].find(c => {
    const it = ITEMS.find(x => x.filename === c.dataset.filename);
    return it && it.count === '' && !c.classList.contains('hidden');
  });
  if (next) next.scrollIntoView({behavior:'smooth', block:'center'});
};

async function init() {
  const r = await fetch('/api/items');
  const j = await r.json();
  ITEMS = j.items;
  setProgress(j.filled, j.total);
  render();
}
init();
</script>
</body></html>
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()

    if not KAPPA_DIR.exists():
        raise SystemExit(f"missing {KAPPA_DIR} - run `python -m src.audit.kappa_audit --prepare` first")
    if not TEMPLATE_CSV.exists():
        raise SystemExit(f"missing {TEMPLATE_CSV} - run `python -m src.audit.kappa_audit --prepare` first")

    INDEX_HTML.write_text(INDEX_TEMPLATE, encoding="utf-8")

    HTTPServer.allow_reuse_address = True
    server = HTTPServer((args.host, args.port), Handler)
    n = len(load_rows())
    print(f"[kappa-server] serving {n} images from {KAPPA_DIR}")
    print(f"[kappa-server] http://{args.host}:{args.port}/kappa_index.html")
    print(f"[kappa-server] writes counts to {TEMPLATE_CSV}")
    print(f"[kappa-server] when done: python -m src.audit.kappa_audit --score")
    print(f"[kappa-server] Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[kappa-server] stopped")


if __name__ == "__main__":
    main()
