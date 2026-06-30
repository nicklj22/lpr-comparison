"""Build a contact-sheet PDF for the Cohen's-kappa re-annotation sample.

Lays out all 200 kappa_sample images as numbered thumbnails so the annotator
can eyeball plate counts page-by-page instead of opening 200 files. The number
drawn on each thumbnail is the 1-based ROW in kappa_template.csv (same order),
so "thumbnail 137 has 1 plate" -> put 1 in row 137 of the CSV.

    python scripts/make_kappa_contact_sheet.py

Output: data/audits/kappa_sample/kappa_contact_sheet.pdf  (+ page PNGs)
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
KAPPA_DIR = REPO_ROOT / "data" / "audits" / "kappa_sample"
TEMPLATE_CSV = KAPPA_DIR / "kappa_template.csv"
OUT_PDF = KAPPA_DIR / "kappa_contact_sheet.pdf"

COLS, ROWS = 5, 5            # 25 thumbnails per page -> 8 pages for 200
CELL_W, CELL_H = 380, 300    # thumbnail box (px)
LABEL_H = 34                 # strip under each thumb for the index
MARGIN = 16
GAP = 10
PAGE_BG = (255, 255, 255)
CELL_BG = (235, 235, 235)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_order() -> list[str]:
    with TEMPLATE_CSV.open(encoding="utf-8") as fh:
        return [row["filename"] for row in csv.DictReader(fh)]


def make_page(names: list[str], start_idx: int, font_idx, font_hdr) -> Image.Image:
    page_w = MARGIN * 2 + COLS * CELL_W + (COLS - 1) * GAP
    page_h = MARGIN * 2 + 30 + ROWS * (CELL_H + LABEL_H) + (ROWS - 1) * GAP
    page = Image.new("RGB", (page_w, page_h), PAGE_BG)
    draw = ImageDraw.Draw(page)
    last = start_idx + len(names) - 1
    draw.text((MARGIN, 6), f"kappa contact sheet  —  images {start_idx}–{last}  "
                           f"(number = CSV row; count plates per image)",
              fill=(0, 0, 0), font=font_hdr)

    for k, name in enumerate(names):
        idx = start_idx + k
        r, c = divmod(k, COLS)
        x0 = MARGIN + c * (CELL_W + GAP)
        y0 = MARGIN + 30 + r * (CELL_H + LABEL_H + GAP)
        draw.rectangle([x0, y0, x0 + CELL_W, y0 + CELL_H], fill=CELL_BG)

        img_path = KAPPA_DIR / name
        try:
            im = Image.open(img_path).convert("RGB")
            im.thumbnail((CELL_W, CELL_H))
            ox = x0 + (CELL_W - im.width) // 2
            oy = y0 + (CELL_H - im.height) // 2
            page.paste(im, (ox, oy))
        except Exception as e:  # noqa: BLE001 - keep building the sheet
            draw.text((x0 + 8, y0 + 8), f"[load error]\n{e}", fill=(200, 0, 0), font=font_idx)

        # index strip
        ly = y0 + CELL_H
        draw.rectangle([x0, ly, x0 + CELL_W, ly + LABEL_H], fill=(30, 30, 30))
        draw.text((x0 + 8, ly + 4), f"{idx}", fill=(255, 230, 0), font=font_idx)
    return page


def main() -> None:
    names = load_order()
    font_idx = _font(24)
    font_hdr = _font(20)
    per_page = COLS * ROWS
    pages: list[Image.Image] = []
    for p, s in enumerate(range(0, len(names), per_page)):
        chunk = names[s:s + per_page]
        page = make_page(chunk, s + 1, font_idx, font_hdr)
        pages.append(page)
        png = KAPPA_DIR / f"kappa_contact_page{p + 1:02d}.png"
        page.save(png)
        print(f"[sheet] wrote {png.name}  ({len(chunk)} thumbs)")

    if pages:
        pages[0].save(OUT_PDF, save_all=True, append_images=pages[1:])
        print(f"[sheet] wrote {OUT_PDF}  ({len(pages)} pages, {len(names)} images)")


if __name__ == "__main__":
    main()
