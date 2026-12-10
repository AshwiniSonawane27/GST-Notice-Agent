"""Multimodal notice reading: turn a notice (PDF, scan or photo) into what the model needs.

NOTICE_READ_MODE decides what is sent for each page:
    auto   (default) text layer for digital pages; for scanned pages and photos: OCR text +
           the page image if the model can see images, otherwise OCR text only
    images text layer + page images for scanned/picture pages (previous behaviour)
    ocr    text only: text layer, or OCR for scanned pages (fastest; works with text-only models)
    both   text layer/OCR + images for every page (most accurate, slowest)
OCR engine: RapidOCR (rapidocr_onnxruntime, or rapidocr on Python 3.13+; no extra program), else
Tesseract (pytesseract + the Tesseract program), else none.

Tables matter most in a GST notice: each numbered row is one allegation and its Total column is
the tax demanded. A plain text layer breaks a table into one cell per line, which made the
model mix up rows. So tables are also given ROW BY ROW, each cell labelled with its column:
    Row 1: Sl.: 1 | Grounds: ITC on motor car ... | Section / Rule: Section 17(5)(a) | ... | Total: 2,24,000.00
Digital PDFs use PyMuPDF's table finder; photos and scans rebuild the table from OCR boxes.
The same table rows feed the automatic extraction checks in notice_checks.py."""
import base64
import hashlib
import io
import re
import statistics
from functools import lru_cache

from config import settings

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

AMOUNT_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?(?![\d,])|(?<![\d.,])\d{4,}(?:\.\d{1,2})?(?![\d,])")
AMOUNT_HEADERS = ("igst", "cgst", "sgst", "utgst", "cess", "total", "amount", "tax", "interest", "penalty")
HEADER_WORDS = AMOUNT_HEADERS + ("sl", "s.no", "section", "rule", "description", "grounds", "particulars",
                                 "discrepancy", "period")


@lru_cache(maxsize=1)
def _ocr_engine():
    try:  # Python 3.12 and older
        from rapidocr_onnxruntime import RapidOCR
        return "rapidocr", RapidOCR()
    except Exception:
        pass
    try:  # Python 3.13+: the newer package "rapidocr" (same engine, new interface)
        from rapidocr import RapidOCR
        return "rapidocr3", RapidOCR()
    except Exception:
        pass
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return "tesseract", pytesseract
    except Exception:
        return None, None


def ocr_available() -> str | None:
    return _ocr_engine()[0]


_OCR_CACHE: dict[str, list] = {}


def ocr_boxes(img: bytes) -> list[tuple[float, float, float, float, str]]:
    """OCR one image -> [(y_center, x_left, x_right, height, text)]. Cached by content, so the
    same notice is OCR'd once even though the model call and the checks both need it."""
    key = hashlib.sha1(img).hexdigest()
    if key in _OCR_CACHE:
        return _OCR_CACHE[key]
    name, engine = _ocr_engine()
    boxes = []
    if name == "rapidocr":
        result, _ = engine(img)
        boxes = boxes_from_rapidocr(result or [])
    elif name == "rapidocr3":
        r = engine(img)
        result = [] if r.boxes is None else list(zip(r.boxes.tolist(), r.txts, r.scores))
        boxes = boxes_from_rapidocr(result)
    elif name == "tesseract":
        from PIL import Image
        d = engine.image_to_data(Image.open(io.BytesIO(img)), config="--psm 6", output_type=engine.Output.DICT)
        for i, t in enumerate(d["text"]):
            if t.strip():
                boxes.append((d["top"][i] + d["height"][i] / 2, d["left"][i], d["left"][i] + d["width"][i],
                              d["height"][i], t))
    boxes.sort()
    _OCR_CACHE[key] = boxes
    if len(_OCR_CACHE) > 20:
        _OCR_CACHE.pop(next(iter(_OCR_CACHE)))
    return boxes


def boxes_from_rapidocr(result) -> list[tuple[float, float, float, float, str]]:
    """RapidOCR quadrilaterals -> (y_center, x_left, x_right, height, text), corrected for skew.
    A phone photo is often tilted by 1-2 degrees; across a 900-pixel-wide table that moves the
    right-hand column a whole line up or down, so cells of one row would land on different
    lines. The page tilt is the median slope of the wide text boxes; y is measured along it."""
    import math
    angles = []
    for box, _text, _conf in result:
        (x0, y0), (x1, y1) = box[0], box[1]
        if x1 - x0 > 80:
            angles.append(math.atan2(y1 - y0, x1 - x0))
    tilt = math.tan(statistics.median(angles)) if angles else 0.0
    out = []
    for box, text, _conf in result:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        cx, cy = sum(xs) / 4, sum(ys) / 4
        out.append((cy - cx * tilt, min(xs), max(xs), max(ys) - min(ys), text))
    return out


def _group_lines(boxes) -> list[list]:
    """Group OCR boxes into text lines (top to bottom), each line sorted left to right."""
    lines, cur, cur_y = [], [], None
    for b in sorted(boxes):
        y, _x1, _x2, h, _t = b
        if cur and abs(y - cur_y) > max(h * 0.6, 8):
            lines.append(sorted(cur, key=lambda c: c[1]))
            cur = []
        if not cur:
            cur_y = y
        cur.append(b)
    if cur:
        lines.append(sorted(cur, key=lambda c: c[1]))
    return lines


def ocr_image(png_or_jpg: bytes) -> str:
    """OCR text, one line per text line, table cells on the same line separated by ' | '."""
    return "\n".join(" | ".join(b[4] for b in line) for line in _group_lines(ocr_boxes(png_or_jpg)))


# ---------------------------------------------------------------- tables
def _clean(cell) -> str:
    return re.sub(r"\s+", " ", str(cell or "")).strip()


def _rows_text(table: list[list[str]], title: str) -> str:
    """Header + rows -> 'Row n: Header: value | Header: value' lines."""
    if not table:
        return ""
    header = [_clean(h) or f"Col{i + 1}" for i, h in enumerate(table[0])]
    out = [f"{title} (one line per table row, each cell labelled with its column):"]
    for n, row in enumerate(table[1:], 1):
        cells = [f"{header[i] if i < len(header) else f'Col{i + 1}'}: {_clean(c)}"
                 for i, c in enumerate(row) if _clean(c)]
        if cells:
            out.append(f"Row {n}: " + " | ".join(cells))
    return "\n".join(out) if len(out) > 1 else ""


def _is_header(row: list[str]) -> bool:
    """At least 3 table words. OCR often drops spaces ('Descriptionofdiscrepancy', 'Taxperiod'),
    so longer words (5+ letters) also count when they appear inside a run-together word."""
    words = " ".join(_clean(c).lower() for c in row)
    hits = sum(1 for w in HEADER_WORDS
               if re.search(rf"\b{re.escape(w)}\b", words) or (len(w) >= 5 and w in words))
    return hits >= 3


def _watermark_chars(page) -> set[str]:
    """Letters of rotated text on the page (watermarks like 'SPECIMEN' or 'DIGITALLY SIGNED').
    The table finder picks up stray letters of a diagonal watermark inside cells."""
    chars = set()
    try:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                dx, dy = line.get("dir", (1, 0))
                if abs(dy) > 0.2:
                    chars.update(c for span in line["spans"] for c in span["text"] if c.strip())
    except Exception:
        pass
    return chars


def _strip_watermark(cell: str, chars: set[str]) -> str:
    if not chars:
        return cell
    words = [w for w in cell.split() if not (len(w) <= 2 and (w.isupper() or w == "-")
                                              and set(w) <= chars)]
    return " ".join(words)


def pdf_tables(page) -> list[list[list[str]]]:
    """Tables on a digital PDF page, header row first. Only tables that look like a demand table
    (a header naming tax/amount columns) are returned; key-value boxes are ignored."""
    out = []
    try:
        found = page.find_tables().tables
    except Exception:
        return out
    wm = _watermark_chars(page)
    for t in found:
        rows = [[_strip_watermark(_clean(c), wm) for c in r] for r in (t.extract() or [])]
        rows = [r for r in rows if any(r)]
        start = next((i for i, r in enumerate(rows) if _is_header(r)), None)
        if start is not None and len(rows) - start >= 2:
            out.append(rows[start:])
    return out


def ocr_table(boxes) -> list[list[str]]:
    """Rebuild the demand table from OCR boxes of a photo or scan.
    1. Header line = a line naming at least 3 table words (IGST, CGST, Total, Section ...).
       Each header box gives one column and its horizontal position.
    2. The table ends at the 'Total' line or at the first full-width paragraph line.
    3. Rows = blocks of text lines in the description column separated by a larger vertical gap
       than normal line spacing; amounts are attached to the block they sit next to.
    Returns [] when no table is found. Approximate: the model also gets the image to check."""
    lines = _group_lines(boxes)
    if not lines:
        return []
    page_w = max(b[2] for b in boxes) - min(b[1] for b in boxes)
    # a header is a row of separate short cells; a sentence above the table that happens to
    # contain "tax", "rule" and "CGST" is one or two long boxes, so it is not a header
    hi = next((i for i, ln in enumerate(lines)
               if len(ln) >= 3 and _is_header([b[4] for b in ln])
               and sum(len(b[4]) <= 25 for b in ln) >= 3), None)
    if hi is None:
        return []
    header = lines[hi]
    cols = []  # (name, x_center, x_left)
    for b in header:
        cols.append((_clean(b[4]), (b[1] + b[2]) / 2, b[1]))
    cols.sort(key=lambda c: c[1])
    if len(cols) < 3:
        return []
    header_y = statistics.mean(b[0] for b in header)

    def col_of(b) -> int:
        cx = (b[1] + b[2]) / 2
        if AMOUNT_RE.fullmatch(b[4].replace(" ", "")) or re.search(r"\d", b[4]) and len(b[4]) <= 14:
            return min(range(len(cols)), key=lambda i: abs(cols[i][1] - cx))
        # text is left aligned: the last column whose header starts left of the text
        best = 0
        for i, c in enumerate(cols):
            if b[1] >= c[2] - 15:
                best = i
        return best

    body, total_line = [], None
    table_left = min(b[1] for b in header)
    for ln in lines[hi + 1:]:
        cells = [b for b in ln if b[2] - b[1] <= 0.6 * page_w]  # drop full-width paragraph boxes
        if not cells:
            break  # a full-width paragraph below the table
        if len(cells) == 1 and cells[0][1] < table_left - 10 and len(cells[0][4]) > 30:
            break  # a paragraph starting left of the table's first column: the table has ended
        text = " ".join(b[4] for b in cells).strip()
        if re.match(r"(?i)tota[l1if]\b", text) or re.search(r"(?i)\btota[l1if]\b", cells[0][4]):
            total_line = cells
            break
        body.extend(cells)
    if not body:
        return []
    amount_cols = {i for i, (name, _x, _l) in enumerate(cols) if any(w in name.lower() for w in AMOUNT_HEADERS)}
    # description column = the text column holding the most characters
    text_cols = {}
    for b in body:
        ci = col_of(b)
        if ci not in amount_cols:
            text_cols[ci] = text_cols.get(ci, 0) + len(b[4])
    desc_col = max(text_cols, key=text_cols.get) if text_cols else 1
    desc_y = sorted(b[0] for b in body if col_of(b) == desc_col)
    if not desc_y:
        return []
    gaps = [b - a for a, b in zip(desc_y, desc_y[1:]) if b - a > 2]
    step = statistics.median(gaps) if gaps else 20
    blocks, cur = [], [desc_y[0]]
    for a, b in zip(desc_y, desc_y[1:]):
        if b - a > step * 1.35:
            blocks.append((cur[0], cur[-1]))
            cur = []
        cur.append(b)
    blocks.append((cur[0], cur[-1]))
    # One-line rows have the same spacing as lines inside a row, so the gaps above cannot split
    # them. Each row has one entry in the last column (its total), so a block holding several
    # last-column entries is split half-way between them.
    last_col = max(range(len(cols)), key=lambda i: cols[i][1])
    anchors = sorted({round(b[0]) for b in body if col_of(b) == last_col and b[0] > header_y})
    merged = []
    for top, bottom in blocks:
        inside = [y for y in anchors if top - step * 0.8 <= y <= bottom + step * 0.8]
        if len(inside) < 2:
            merged.append((top, bottom))
            continue
        cuts = [(a + b) / 2 for a, b in zip(inside, inside[1:])]
        ys = [y for y in desc_y if top <= y <= bottom]
        start = top
        for cut in cuts:
            part = [y for y in ys if start <= y < cut]
            if part:
                merged.append((part[0], part[-1]))
            start = cut
        part = [y for y in ys if y >= start]
        if part:
            merged.append((part[0], part[-1]))
    blocks = merged or blocks

    def row_of(y: float) -> int:
        for i, (top, bottom) in enumerate(blocks):
            if top - step * 0.8 <= y <= bottom + step * 0.8:
                return i
        return min(range(len(blocks)), key=lambda i: min(abs(y - blocks[i][0]), abs(y - blocks[i][1])))

    grid = [["" for _ in cols] for _ in blocks]
    for b in sorted(body, key=lambda b: (b[0], b[1])):
        if b[0] <= header_y:
            continue
        r, c = row_of(b[0]), col_of(b)
        grid[r][c] = (grid[r][c] + " " + b[4]).strip()
    table = [[c[0] for c in cols]] + grid
    if total_line:
        trow = ["" for _ in cols]
        for b in total_line:
            ci = col_of(b)
            trow[ci] = (trow[ci] + " " + b[4]).strip()
        table.append(trow)
    return table


# ---------------------------------------------------------------- whole document
_DOC_CACHE: dict[str, dict] = {}


def _mode(vision: bool) -> str:
    mode = settings.notice_read_mode
    if mode not in ("auto", "images", "ocr", "both"):
        mode = "auto"
    if not vision and mode in ("images", "both", "auto"):
        mode = "ocr"  # a text-only model can't use images
    if settings.ollama_send_images == "always" and vision and mode == "auto":
        mode = "both"
    return mode


def _has_pictures(page) -> bool:
    """Pictures or drawings (charts, stamps, tables drawn as graphics) cover a large part of
    the page, so the text layer alone would miss them."""
    area = abs(page.rect)
    if not area:
        return False
    covered = sum(abs(fitz.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    try:
        covered += sum(abs(d["rect"] & page.rect) for d in page.get_drawings()
                       if d["rect"].width > 40 and d["rect"].height > 40)
    except Exception:
        pass
    return covered / area > 0.25


def analyse_document(data: bytes, mime: str) -> dict:
    """Text and tables of a notice, independent of the model. Cached by content.
    Returns {"pages": [{"text", "tables", "scanned", "pictures", "png"}], "text", "tables", "ocr"}."""
    key = hashlib.sha1(data).hexdigest() + mime
    if key in _DOC_CACHE:
        return _DOC_CACHE[key]
    pages = []
    if mime == "application/pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        for page in doc:
            layer = page.get_text("text")
            scanned = len(layer.strip()) < 200
            entry = {"text": layer, "tables": [], "scanned": scanned,
                     "pictures": (not scanned) and _has_pictures(page), "png": None}
            if scanned:
                entry["png"] = page.get_pixmap(dpi=max(settings.ollama_dpi, 150)).tobytes("png")
                if ocr_available():
                    boxes = ocr_boxes(entry["png"])
                    entry["text"] = ocr_image(entry["png"])
                    t = ocr_table(boxes)
                    entry["tables"] = [t] if t else []
            else:
                entry["tables"] = pdf_tables(page)
            pages.append(entry)
    else:
        text, tables = "", []
        if ocr_available():
            boxes = ocr_boxes(data)
            text = ocr_image(data)
            t = ocr_table(boxes)
            tables = [t] if t else []
        pages.append({"text": text, "tables": tables, "scanned": True, "pictures": False, "png": None})
    result = {"pages": pages, "ocr": any(p["scanned"] for p in pages),
              "text": "\n".join(p["text"] for p in pages),
              "tables": [t for p in pages for t in p["tables"]]}
    _DOC_CACHE[key] = result
    if len(_DOC_CACHE) > 10:
        _DOC_CACHE.pop(next(iter(_DOC_CACHE)))
    return result


def _tables_text(tables, scanned: bool) -> str:
    title = "TABLE rebuilt from OCR - check figures against the image" if scanned else "TABLE"
    return "\n\n".join(_rows_text(t, title) for t in tables if t)


def read_pdf(data: bytes, vision: bool, max_pages: int, dpi: int) -> tuple[str, list[str]]:
    """Returns (text for the prompt, list of base64 PNG page images)."""
    mode = _mode(vision)
    info = analyse_document(data, "application/pdf")
    doc = fitz.open(stream=data, filetype="pdf")
    texts, images = [], []
    for i, (page, p) in enumerate(zip(doc, info["pages"])):
        need_image = mode == "both" or (mode in ("auto", "images") and (p["scanned"] or p["pictures"]))
        text = p["text"]
        if p["scanned"] and mode in ("auto", "ocr", "both") and ocr_available():
            text = "(OCR of scanned page - check figures against the image)\n" + text
        tables = _tables_text(p["tables"], p["scanned"])
        texts.append(f"--- Page {i + 1} ---\n{text}" + (f"\n\n{tables}" if tables else ""))
        if need_image and len(images) < max_pages:
            png = p["png"] or page.get_pixmap(dpi=dpi).tobytes("png")
            images.append(base64.b64encode(png).decode())
    out = "\n".join(texts)
    if len(out.strip()) < 100 and not images:
        out = "(This PDF has no readable text and OCR is not installed: pip install rapidocr_onnxruntime)"
    elif len(out.strip()) < 100:
        out = "(This PDF has no text layer; read it from the page images.)"
    return out, images


def read_image(data: bytes, vision: bool) -> tuple[str, list[str]]:
    """A photo or scan of a notice."""
    mode = _mode(vision)
    text = ""
    if mode in ("auto", "ocr", "both") and ocr_available():
        info = analyse_document(data, "image")
        text = "(OCR of the notice image - check figures against the image)\n" + info["text"]
        tables = _tables_text(info["tables"], True)
        if tables:
            text += "\n\n" + tables
    images = [base64.b64encode(data).decode()] if mode in ("auto", "images", "both") else []
    if not text and not images:
        text = "(Image could not be read: install OCR with pip install rapidocr_onnxruntime)"
    return text, images