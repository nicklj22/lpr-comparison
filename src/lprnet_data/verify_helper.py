"""Generate paginated HTML pages for fast in-page LPRNet label verification.

Reads `data/lpr_crops/labels_ocr.csv` and writes paginated HTML grids that show
each crop with an editable label input plus OK / DROP / RESET buttons. The
buttons talk to a tiny local server at `scripts/verify_server.py`, which
persists changes to `data/lpr_crops/verify_overrides.csv` (same schema as
before, so `build_dataset.py` is unchanged).

Workflow:
    1. python -m src.lprnet_data.ocr_label
    2. python -m src.lprnet_data.verify_helper        # writes verify_index_*.html
    3. python scripts/verify_server.py                # serves at 127.0.0.1:8765
    4. open the URL in your browser, click through, type corrections, hit OK
    5. python -m src.lprnet_data.build_dataset        # merges everything

If you open the HTML files directly (file://) without running the server, the
page degrades to read-only mode and shows a banner. Inputs/buttons are hidden.

Outputs:
    data/lpr_crops/verify_index.html         page 1 (also linked as start page)
    data/lpr_crops/verify_index_{N}.html     pages 1..N
    data/lpr_crops/verify_overrides.csv      template if missing (server writes here)
"""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

from src.utils.paths import REPO_ROOT


LPR_CROPS = REPO_ROOT / "data" / "lpr_crops"
LABELS_OCR_CSV = LPR_CROPS / "labels_ocr.csv"
OVERRIDES_CSV = LPR_CROPS / "verify_overrides.csv"
INDEX_HTML = LPR_CROPS / "verify_index.html"

# --test mode: verify the e2e_eval answer key (src.eval.build_test_gt) instead of
# the LPRNet training labels. Separate CSV, crop dir, overrides file, and HTML so
# the two verification passes never touch each other.
LABELS_TEST_CSV = LPR_CROPS / "labels_test.csv"
TEST_OVERRIDES_CSV = LPR_CROPS / "verify_test_overrides.csv"
TEST_INDEX_HTML = LPR_CROPS / "verify_test_index.html"


CSS = """
:root { color-scheme: dark; }
body { font-family: system-ui, sans-serif; margin: 1rem; background: #111; color: #ddd; }
h1 { font-size: 1.05rem; margin: 0 0 0.5rem 0; }
header { position: sticky; top: 0; background: #111; padding: 0.5rem 0; border-bottom: 1px solid #222; z-index: 10; }
header .row { display: flex; gap: 0.75rem; align-items: center; flex-wrap: wrap; }
nav a, nav b { display: inline-block; padding: 0.15rem 0.4rem; }
nav a { color: #6cf; text-decoration: none; }
nav b { color: #fff; background: #333; border-radius: 3px; }
.banner { display: none; background: #4a2a2a; color: #fbb; padding: 0.5rem 0.75rem; border-radius: 4px; margin: 0.5rem 0; }
body[data-server-mode="0"] .banner { display: block; }
body[data-server-mode="0"] .actions { display: none; }
body[data-server-mode="0"] input.lbl { pointer-events: none; opacity: 0.7; }
.legend { font-size: 0.75rem; color: #888; }
.legend span { padding: 0 0.4rem; border-radius: 3px; margin-right: 0.3rem; }
.controls label { font-size: 0.85rem; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.75rem; margin-top: 0.75rem; }
.card { background: #1c1c1c; padding: 0.5rem; border: 1px solid #333; border-radius: 4px; border-left-width: 3px; }
.card img { width: 100%; height: 64px; object-fit: contain; background: #000; border-radius: 2px; }
.card .ocr { font-size: 0.7rem; color: #777; text-align: center; padding-top: 0.25rem; font-family: ui-monospace, monospace; }
.card input.lbl { width: 100%; box-sizing: border-box; background: #000; color: #eee; border: 1px solid #444; border-radius: 3px; font-family: ui-monospace, monospace; font-size: 1rem; text-align: center; letter-spacing: 0.06em; padding: 0.3rem; margin: 0.3rem 0; text-transform: uppercase; }
.card .actions { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.25rem; }
.card button { padding: 0.3rem 0; font-size: 0.75rem; background: #2a2a2a; color: #eee; border: 1px solid #444; border-radius: 3px; cursor: pointer; }
.card button:hover { background: #333; border-color: #666; }
.card .btn-ok:hover { border-color: #5c5; }
.card .btn-drop:hover { border-color: #c55; }
.card .meta { font-size: 0.65rem; color: #666; margin-top: 0.2rem; text-align: center; }
.card .fname { font-size: 0.55rem; color: #444; word-break: break-all; margin-top: 0.15rem; }
.card[data-state="ok"] { border-color: #2a5; border-left-color: #2a5; background: #112418; }
.card[data-state="drop"] { border-color: #a33; border-left-color: #a33; background: #241212; }
.card[data-state="drop"] input.lbl { text-decoration: line-through; opacity: 0.6; }
.card[data-state="diverged"] { border-left-color: #fc6; }
.card[data-state="warn"] { border-color: #c93; border-left-color: #c93; background: #2a2418; }
.card[data-state="prefilled"] { border-left-color: #69a; opacity: 0.85; }
.card[data-state="untouched"] { border-left-color: #555; }
.src-ds25 { box-shadow: inset 4px 0 0 #f66; }
.src-ds26 { box-shadow: inset 4px 0 0 #fa6; }
.src-ds27 { box-shadow: inset 4px 0 0 #ff6; }
.src-ds28 { box-shadow: inset 4px 0 0 #6f6; }
.src-ds29 { box-shadow: inset 4px 0 0 #6cf; }
"""

JS = r"""
const STATE = { overrides: {}, serverMode: false };
const TNKB = /^[A-Z]{1,2}\d{1,4}[A-Z]{1,3}$/;

async function fetchStatus() {
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    if (!r.ok) throw new Error("status not ok");
    const j = await r.json();
    STATE.overrides = j.overrides || {};
    STATE.serverMode = true;
    return true;
  } catch (e) {
    STATE.serverMode = false;
    return false;
  }
}

async function postJSON(path, body) {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error("non-200");
    return await r.json();
  } catch (e) {
    // Server gone (hibernate, restart, etc.) — flip to read-only so the
    // banner shows and clicks stop being silent no-ops.
    STATE.serverMode = false;
    document.body.dataset.serverMode = "0";
    return null;
  }
}

function setCardState(card) {
  const fname = card.dataset.filename;
  const ocrLabel = card.dataset.ocrLabel;
  const prefilled = card.dataset.prefilled === "1";
  const input = card.querySelector("input.lbl");
  if (!input) return;
  const cur = input.value.trim().toUpperCase();
  const override = STATE.overrides[fname];
  if (override === undefined) {
    if (prefilled && cur === ocrLabel) card.dataset.state = "prefilled";
    else card.dataset.state = (cur === ocrLabel || cur === "") ? "untouched" : "diverged";
  } else if (override === "") {
    card.dataset.state = "drop";
  } else if (cur !== override) {
    card.dataset.state = "diverged";
  } else if (!TNKB.test(override)) {
    card.dataset.state = "warn";
  } else {
    card.dataset.state = "ok";
  }
}

function setupCard(card) {
  const fname = card.dataset.filename;
  const ocrLabel = card.dataset.ocrLabel;
  const input = card.querySelector("input.lbl");
  if (!input) return;
  const override = STATE.overrides[fname];
  if (override !== undefined && override !== "") {
    input.value = override;
  } else {
    input.value = ocrLabel;
  }
  setCardState(card);
  input.addEventListener("input", () => {
    input.value = input.value.toUpperCase().replace(/\s+/g, "");
    setCardState(card);
  });
  input.addEventListener("focus", () => input.select());
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); doOK(card); }
    else if (e.key === "Escape") { e.preventDefault(); doReset(card); }
  });
  card.querySelector(".btn-ok").addEventListener("click", () => doOK(card));
  card.querySelector(".btn-drop").addEventListener("click", () => doDrop(card));
  card.querySelector(".btn-reset").addEventListener("click", () => doReset(card));
}

async function doOK(card) {
  if (!STATE.serverMode) return;
  const fname = card.dataset.filename;
  const input = card.querySelector("input.lbl");
  const label = input.value.trim().toUpperCase();
  input.value = label;
  const res = await postJSON("/api/save", { filename: fname, corrected_label: label });
  if (res === null) return;  // server went away; banner now shows
  STATE.overrides[fname] = label;
  setCardState(card);
  updateProgress();
  applyFilter();
  focusNext(card);
}

async function doDrop(card) {
  if (!STATE.serverMode) return;
  const fname = card.dataset.filename;
  const res = await postJSON("/api/drop", { filename: fname });
  if (res === null) return;
  STATE.overrides[fname] = "";
  setCardState(card);
  updateProgress();
  applyFilter();
  focusNext(card);
}

async function doReset(card) {
  if (!STATE.serverMode) return;
  const fname = card.dataset.filename;
  const res = await postJSON("/api/clear", { filename: fname });
  if (res === null) return;
  delete STATE.overrides[fname];
  card.querySelector("input.lbl").value = card.dataset.ocrLabel;
  setCardState(card);
  updateProgress();
  applyFilter();
}

function focusNext(card) {
  const cards = [...document.querySelectorAll(".card")];
  const start = cards.indexOf(card);
  for (let j = start + 1; j < cards.length; j++) {
    if (cards[j].style.display === "none") continue;
    const inp = cards[j].querySelector("input.lbl");
    if (inp) {
      inp.focus();
      cards[j].scrollIntoView({ block: "center", behavior: "smooth" });
      return;
    }
  }
}

function updateProgress() {
  let total = 0, needsWork = 0, ok = 0, dropped = 0, warned = 0, prefilled = 0;
  for (const card of document.querySelectorAll(".card")) {
    total++;
    const s = card.dataset.state;
    if (s === "ok") ok++;
    else if (s === "drop") dropped++;
    else if (s === "warn") warned++;
    else if (s === "prefilled") prefilled++;
    else needsWork++;
  }
  document.getElementById("progress").textContent =
    `${needsWork} unreviewed on this page · ${ok} ok · ${dropped} drop · ${warned} warn · ${prefilled} prefilled (${total} total)`;
}

function applyFilter() {
  const onlyUnreviewed = document.getElementById("filter-unreviewed").checked;
  const onlySource = document.getElementById("filter-source").value;
  for (const card of document.querySelectorAll(".card")) {
    const s = card.dataset.state;
    let hide = false;
    if (onlyUnreviewed && (s === "ok" || s === "drop" || s === "prefilled")) hide = true;
    if (onlySource && card.dataset.source !== onlySource) hide = true;
    card.style.display = hide ? "none" : "";
  }
}

async function refreshStatus() {
  const prev = STATE.serverMode;
  const ok = await fetchStatus();
  document.body.dataset.serverMode = ok ? "1" : "0";
  if (ok && !prev) {
    // server came back (e.g. after hibernate) — re-apply overrides without
    // clobbering any unsaved typing.
    document.querySelectorAll(".card").forEach((card) => {
      const input = card.querySelector("input.lbl");
      if (!input) return;
      const fname = card.dataset.filename;
      const override = STATE.overrides[fname];
      const isDiverged = card.dataset.state === "diverged";
      if (!isDiverged) {
        input.value = (override !== undefined && override !== "")
          ? override
          : card.dataset.ocrLabel;
      }
      setCardState(card);
    });
    updateProgress();
    applyFilter();
  }
}

(async () => {
  await refreshStatus();
  document.querySelectorAll(".card").forEach(setupCard);
  updateProgress();
  applyFilter();
  document.getElementById("filter-unreviewed").addEventListener("change", applyFilter);
  document.getElementById("filter-source").addEventListener("change", applyFilter);
  document.getElementById("focus-first").addEventListener("click", (e) => {
    e.preventDefault();
    const cards = [...document.querySelectorAll(".card")].filter((c) => c.style.display !== "none");
    if (cards.length) {
      const inp = cards[0].querySelector("input.lbl");
      if (inp) { inp.focus(); cards[0].scrollIntoView({ block: "center" }); }
    }
  });
  // Auto-recover after hibernate / network blip: re-check the server when the
  // tab becomes visible or regains focus, when the OS reports back online,
  // and once every 30 s as a backstop.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") refreshStatus();
  });
  window.addEventListener("focus", refreshStatus);
  window.addEventListener("online", refreshStatus);
  setInterval(refreshStatus, 30000);
})();
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--page-size", type=int, default=200)
    p.add_argument(
        "--test",
        action="store_true",
        help="verify the e2e_eval test answer key (labels_test.csv / test_crops/) "
        "instead of the LPRNet training labels",
    )
    return p.parse_args()


def page_html(
    chunk: list[dict],
    page_idx: int,
    n_pages: int,
    sources_in_chunk: list[str],
    img_prefix: str = "images",
    index_basename: str = "verify_index",
) -> str:
    out: list[str] = []
    out.append("<!doctype html>\n<html><head><meta charset=\"utf-8\">")
    out.append("<title>LPRNet label verify</title>")
    out.append(f"<style>{CSS}</style>")
    out.append("</head><body data-server-mode=\"0\">")
    out.append("<header>")
    out.append("<div class=\"row\">")
    out.append(f"<h1>LPRNet verify - page {page_idx+1}/{n_pages} ({len(chunk)} rows)</h1>")
    out.append("<span id=\"progress\" class=\"legend\">-</span>")
    out.append("<a href=\"#\" id=\"focus-first\" class=\"legend\" style=\"color:#6cf\">[jump to first visible]</a>")
    out.append("</div>")
    out.append("<div class=\"row controls\">")
    out.append("<nav>")
    for j in range(n_pages):
        if j == page_idx:
            out.append(f"<b>{j+1}</b>")
        else:
            out.append(f'<a href="{index_basename}_{j+1}.html">{j+1}</a>')
    out.append("</nav>")
    out.append('<label><input type="checkbox" id="filter-unreviewed" checked> show only unreviewed</label>')
    out.append('<label>source: <select id="filter-source"><option value="">all</option>')
    for src in sources_in_chunk:
        out.append(f'<option value="{html.escape(src)}">{html.escape(src)}</option>')
    out.append("</select></label>")
    out.append("</div>")
    out.append('<div class="banner">read-only mode - run <code>python scripts/verify_server.py</code> from the repo root, then open <code>http://127.0.0.1:8765/verify_index.html</code> to enable inline editing.</div>')
    out.append('<div class="legend">')
    out.append('<span style="border-left:3px solid #555;background:#1c1c1c">untouched</span>')
    out.append('<span style="border-left:3px solid #fc6;background:#1c1c1c">edited (unsaved)</span>')
    out.append('<span style="border-left:3px solid #2a5;background:#112418">ok</span>')
    out.append('<span style="border-left:3px solid #a33;background:#241212">drop</span>')
    out.append('<span style="border-left:3px solid #c93;background:#2a2418">warn (regex)</span>')
    out.append('<span style="border-left:3px solid #69a;background:#1c1c1c">prefilled (filename-derived, trustworthy)</span>')
    out.append("&middot; Enter=OK &middot; Esc=Reset")
    out.append("</div>")
    out.append("</header>")
    out.append('<div class="grid">')
    for r in chunk:
        src = r["source"]
        cls = f"src-{src}"
        img_path = f"{img_prefix}/{r['filename']}"
        ocr_label = (r.get("label") or "").strip().upper()
        prefilled = "1" if (r.get("verified", "").lower() == "true") else "0"
        out.append(
            f'<div class="card {cls}" data-state="untouched" '
            f'data-filename="{html.escape(r["filename"], quote=True)}" '
            f'data-ocr-label="{html.escape(ocr_label, quote=True)}" '
            f'data-source="{html.escape(src, quote=True)}" '
            f'data-prefilled="{prefilled}">'
            f'<img src="{html.escape(img_path)}" loading="lazy">'
            f'<div class="ocr">ocr: {html.escape(ocr_label) or "&lt;empty&gt;"}</div>'
            f'<input class="lbl" type="text" maxlength="10" autocomplete="off" spellcheck="false">'
            f'<div class="actions">'
            f'<button class="btn-ok" title="confirm input as label (Enter)">OK</button>'
            f'<button class="btn-drop" title="exclude this crop">DROP</button>'
            f'<button class="btn-reset" title="undo / remove override (Esc)">RESET</button>'
            f"</div>"
            f'<div class="meta">{html.escape(src)} &middot; {html.escape(r["parse_method"])}</div>'
            f'<div class="fname">{html.escape(r["filename"])}</div>'
            f"</div>"
        )
    out.append("</div>")
    out.append(f"<script>{JS}</script>")
    out.append("</body></html>")
    return "".join(out)


def main() -> None:
    args = parse_args()

    if args.test:
        src_csv = LABELS_TEST_CSV
        overrides_csv = TEST_OVERRIDES_CSV
        index_html = TEST_INDEX_HTML
        index_basename = "verify_test_index"
        img_prefix = "test_crops"
        build_cmd = "python -m src.eval.build_test_gt"
        server_flag = " --test"
    else:
        src_csv = LABELS_OCR_CSV
        overrides_csv = OVERRIDES_CSV
        index_html = INDEX_HTML
        index_basename = "verify_index"
        img_prefix = "images"
        build_cmd = "python -m src.lprnet_data.ocr_label"
        server_flag = ""

    if not src_csv.exists():
        raise SystemExit(f"missing {src_csv} - run `{build_cmd}` first")

    if not overrides_csv.exists():
        overrides_csv.write_text("filename,corrected_label\n", encoding="utf-8")
        print(f"[verify] created override template: {overrides_csv}")

    with src_csv.open(encoding="utf-8") as fh:
        rows = sorted(
            csv.DictReader(fh),
            key=lambda r: (r["source"], 0 if r["parse_method"] == "ocr" else 1, r["filename"]),
        )

    n_pages = max(1, (len(rows) + args.page_size - 1) // args.page_size)
    print(f"[verify] {len(rows)} rows over {n_pages} pages")

    for i in range(n_pages):
        chunk = rows[i * args.page_size : (i + 1) * args.page_size]
        sources_in_chunk = sorted({r["source"] for r in chunk})
        content = page_html(chunk, i, n_pages, sources_in_chunk, img_prefix, index_basename)
        (LPR_CROPS / f"{index_basename}_{i+1}.html").write_text(content, encoding="utf-8")
        if i == 0:
            index_html.write_text(content, encoding="utf-8")

    print(f"[verify] wrote {index_html} and {n_pages} paginated files")
    print(f"[verify] start the server:  python scripts/verify_server.py{server_flag}")
    print(f"[verify] then open:         http://127.0.0.1:8765/{index_basename}.html")


if __name__ == "__main__":
    main()
