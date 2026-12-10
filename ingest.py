"""PDF ingestion: text extraction (with OCR fallback), metadata detection and
section-aware chunking for GST Acts, Rules, notifications and circulars."""
import bisect
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import date

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

from config import settings

# "amendment" = an amending Act (e.g. Finance Act 2025, CGST (Amendment) Act 2023).
# Base Acts plus every amending Act together give the law as in force on any date.
# "commentary" = ICAI Background Material on GST (bare text + explanation, FAQs, case laws).
DOC_KINDS = ["act", "rules", "amendment", "forms", "notification", "circular", "commentary", "other"]

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9

# "16. \nEligibility and conditions for taking input tax credit.— (1) ..."
# "99. Scrutiny of returns.- (1) ..."   (title may wrap onto a second line)
HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\[|\[)?(\d{1,3}[A-Z]{0,3})\.[ \t]*(?:\n[ \t]*)?\[?"
    r"([A-Z][^\n]{2,200}?(?:\n[^\n]{0,200}?){0,3})\.\]?\s?[\u2014\u2013\-]{1,2}"
)
SCHEDULE_RE = re.compile(r"(?m)^[ \t]*(SCHEDULE[ \t]+[IVX]+)\b")


def _num(section: str) -> int:
    return int(re.match(r"\d+", section).group())


def _find_headings(full: str) -> list[tuple[int, str, str]]:
    """Section/rule headings in reading order. Numbers must move forward steadily, which drops
    numbered list items (schedule entries, explanations) that look like headings."""
    out, last = [], 0
    for h in HEADING_RE.finditer(full):
        n = _num(h.group(1))
        if last <= n <= last + 15:
            title = re.sub(r"\s+", " ", h.group(2)).strip(" [")
            out.append((h.start(), h.group(1), title[:150]))
            last = n
    for s in SCHEDULE_RE.finditer(full):
        if out and s.start() > out[-1][0]:
            label = "Schedule " + s.group(1).split()[-1].upper()
            out.append((s.start(), label, label))
    return sorted(out)


@dataclass
class Chunk:
    text: str
    metadata: dict


# ---------------------------------------------------------------- extraction
def _ocr_page(page) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        pix = page.get_pixmap(dpi=300)
        return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    except Exception:
        return ""


def extract_pages(data: bytes, ocr: bool = True) -> list[tuple[int, str]]:
    """Return [(page_number, text)]. Pages with almost no text layer are OCR'd if possible."""
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if ocr and len(text.strip()) < 40:
            text = _ocr_page(page) or text
        pages.append((i, text))
    return pages


# ---------------------------------------------------------------- metadata
def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def detect_as_on(text: str, filename: str = "") -> date | None:
    """Find the 'amended up to' date printed in the PDF, or a DDMMYYYY date in the file name."""
    flat = re.sub(r"\s+", " ", text)
    m = re.search(r"(?:amended|updated)\s+(?:up\s*to|upto|till|as on)\s+(\d{1,2})\s?(?:st|nd|rd|th)?"
                  r"\s+([A-Za-z]+),?\s+(\d{4})", flat, re.I)
    if m and m.group(2).lower() in MONTHS:
        return _safe_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"as\s+on\s+(?:the\s+)?(\d{1,2})\s?(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})", flat, re.I)
    if m and m.group(2).lower() in MONTHS:
        return _safe_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = re.search(r"as\s+on\s+(\d{1,2})[./-](\d{1,2})[./-](\d{4})", flat, re.I)
    if m:
        return _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.search(r"(?<!\d)(\d{2})(\d{2})(20\d{2})(?!\d)", filename)
    if m:
        return _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return None


def detect_kind(text: str, filename: str) -> str:
    probe = (filename + " " + text[:3000]).lower()
    if "background material" in probe and "gst" in probe:
        return "commentary"
    title = (filename + " " + re.sub(r"\s+", " ", text)[:250]).lower()
    consolidated = re.search(r"as on|as amended|list of amending acts", title)
    if not consolidated and re.search(
            r"finance\s*(\(no\.\s*\d\))?\s*act|\(amendment\)\s*act|second amendment", title):
        return "amendment"
    if "form" in filename.lower() and "rules" in probe:
        return "forms"
    if "rules" in probe[:400] or re.search(r"\brules,?\s+20\d\d", probe):
        return "rules"
    if "circular" in probe[:600]:
        return "circular"
    if "notification" in probe[:600]:
        return "notification"
    if re.search(r"\bact\b", probe):
        return "act"
    return "other"


def detect_law(text: str, filename: str) -> str:
    probe = (filename + " " + text[:4000]).lower()
    if "integrated goods and services tax" in probe or "igst" in probe:
        return "IGST"
    if "union territory goods and services tax" in probe or "utgst" in probe:
        return "UTGST"
    if "compensation to states" in probe:
        return "GST Compensation"
    if "central goods and services tax" in probe or "cgst" in probe or "a2017-12" in probe:
        return "CGST"
    if "maharashtra goods and services tax" in probe or "mgst" in probe:
        return "MGST"
    return "GST"


def inspect_pdf(data: bytes, filename: str) -> dict:
    """Quick look at a PDF before indexing, so the user can confirm what was detected."""
    pages = extract_pages(data, ocr=False)
    head = "\n".join(t for _, t in pages[:3])
    empty = sum(1 for _, t in pages if len(t.strip()) < 40)
    as_on = detect_as_on(head, filename)
    return {
        "pages": len(pages),
        "scanned_pages": empty,
        "kind": detect_kind(head, filename),
        "law": detect_law(head, filename),
        "as_on": as_on,
    }


# ---------------------------------------------------------------- chunking
def _split_paragraphs(text: str, max_chars: int, overlap: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n|(?<=[.;:])\s*\n(?=\s*\()", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > max_chars:  # very long paragraph: hard split
            for i in range(0, len(p), max_chars - overlap):
                piece = p[i:i + max_chars]
                if cur:
                    chunks.append(cur)
                    cur = ""
                chunks.append(piece)
            continue
        if len(cur) + len(p) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = (cur + "\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def _clean(text: str) -> str:
    text = re.sub(r"Page \d+ of \d+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_chunks(data: bytes, filename: str, kind: str, law: str, as_on: date | None,
                 publisher: str = "", url: str = "") -> tuple[str, list[Chunk]]:
    """Return (doc_id, chunks). Acts and Rules are split section-by-section so every chunk
    carries its section/rule number; other documents are split by paragraph."""
    pages = None
    if kind == "commentary":  # ICAI Background Material: its own section-aware parser
        from ingest_bgm import build_bgm_chunks
        doc_id, chunks = build_bgm_chunks(data, filename, as_on, publisher or "ICAI", url)
        pages = extract_pages(data)
        # Another book or article marked "commentary" doesn't follow the ICAI layout and gives
        # few or no chunks: fall back to the paragraph splitter so nothing is lost.
        if len(chunks) >= max(10, len(pages) // 2):
            return doc_id, chunks
    doc_id = hashlib.sha1(data).hexdigest()[:12]
    pages = pages or extract_pages(data)
    offsets, parts, pos = [], [], 0
    for num, text in pages:
        offsets.append((pos, num))
        parts.append(text)
        pos += len(text) + 1
    full = "\n".join(parts)
    starts = [o for o, _ in offsets]

    def page_at(i: int) -> int:
        return offsets[max(bisect.bisect_right(starts, i) - 1, 0)][1]

    units: list[tuple[str, str, int, str]] = []  # (section, title, page, text)
    if kind in ("act", "rules"):
        heads = _find_headings(full)
        first = heads[0][0] if heads else len(full)
        if full[:first].strip():
            units.append(("", "Preliminary text", 1, full[:first]))
        for i, (start, section, title) in enumerate(heads):
            end = heads[i + 1][0] if i + 1 < len(heads) else len(full)
            units.append((section, title, page_at(start), full[start:end]))
    else:
        for num, text in pages:
            units.append(("", "", num, text))

    chunks: list[Chunk] = []
    label = {"act": "Section", "rules": "Rule"}.get(kind, "")
    for section, title, page, text in units:
        for j, piece in enumerate(_split_paragraphs(_clean(text), settings.chunk_chars,
                                                    settings.chunk_overlap)):
            header = f"{law} {kind.title()} {label} {section} - {title}".strip() if section else ""
            chunks.append(Chunk(
                text=(header + "\n" + piece) if header else piece,
                metadata={
                    "doc_id": doc_id, "source": filename, "kind": kind, "law": law,
                    "section": section, "title": title, "page": page, "part": j,
                    "as_on": as_on.isoformat() if as_on else "",
                    "publisher": publisher, "url": url,
                }))
    return doc_id, chunks