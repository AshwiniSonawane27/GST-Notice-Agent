"""Parser for the ICAI "Background Material on GST" (BGM) volumes.

Each chapter of the BGM has the same layout:
    Chapter opening page (list of sections and rules)          -> skipped
    "Statutory Provisions"  -> bare text of the section, then the related rules
    "Related Provisions of the Statute" table                  -> commentary
    "73.1. Introduction", "73.2. Analysis", "73.3. Issues and Concerns", "73.4. FAQs"
                                                               -> commentary on Section 73
    "73.5. MCQs"                                               -> skipped (exam questions)

So one PDF gives three kinds of chunks, all tagged with the section/rule number:
    kind="act"         bare text of a section   (law = CGST / IGST / UTGST / GST Compensation)
    kind="rules"       bare text of a rule
    kind="commentary"  ICAI explanation, issues, FAQs, case laws for a section
Every chunk also has doc_kind="commentary" so the knowledge base list shows the book as one
document. The printed book page number is stored in "page" so a CA can open the book there."""
import hashlib
import re
from datetime import date

from config import settings

# ---------------------------------------------------------------- page header
CH_RE = re.compile(r"^Ch\s*(\d+)\s*:\s*(.+)$")
RANGE_RE = re.compile(r"^Sec\.\s*([\dA-Z]+)(?:\s*[-\u2013]\s*([\dA-Z]+))?"
                      r"(?:\s*/\s*Rule\s*([\dA-Z]+)(?:\s*[-\u2013]\s*([\dA-Z]+))?)?")
LAW_RE = re.compile(r"^(CGST|IGST|UTGST|GST Compensation) Act$")
PAGE_NO_RE = re.compile(r"^\d{1,4}$")
PAGE_MARK, PAGE_END = "\u27e6p", "\u27e7"          # internal page marker: ⟦p1364⟧
MARK_RE = re.compile(r"\s*\u27e6p(\d+)\u27e7\s*")
CHAPTER_OPEN_RE = re.compile(r"^Chapter\s+\d+\s*$")

# ---------------------------------------------------------------- body markers
STATUTE_START_RE = re.compile(r"^Statutory\s+Provisions?\s*:?\s*$", re.I)
RELATED_RE = re.compile(r"^Related\s+Provisions?(\s+of\s+the\s+Statute)?\s*:?\s*$", re.I)
# "73.1. Introduction", "16.4 FAQs", "74A.2. Analysis"
COMMENT_HEAD_RE = re.compile(r"^(\d{1,3}[A-Z]{0,2})\.(\d{1,2})\.?\s+([A-Z][^\n]{2,80})$")
# "73. Determination of tax ...", "1[37A. Reversal of ...", "16." (title on the next line)
STATUTE_HEAD_RE = re.compile(
    r"^(?:\d{1,3}\[(?:Section\s+|Rule\s+)?(\d{1,3}[A-Z]{0,2})\.?|(?:Section\s+|Rule\s+)?(\d{1,3}[A-Z]{0,2})\.)"
    r"\s*(.*)$")


def _head(m) -> tuple[str, str]:
    return m.group(1) or m.group(2), m.group(3)


def _n(x: str) -> int:
    m = re.match(r"\d+", x or "")
    return int(m.group()) if m else -1


def _in(num: str, lo: str | None, hi: str | None) -> bool:
    if not lo:
        return False
    return _n(lo) <= _n(num) <= _n(hi or lo)


def _strip_header(lines: list[str], state: dict) -> tuple[list[str], int | None]:
    """Remove the running header; update chapter/law/ranges in state. Returns (body, book page)."""
    page_no = None
    i = 0
    while i < min(len(lines), 7):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if m := CH_RE.match(s):
            state.update(chapter=m.group(1), chapter_title=m.group(2).strip())
        elif m := RANGE_RE.match(s):
            state.update(sec_lo=m.group(1), sec_hi=m.group(2), rule_lo=m.group(3), rule_hi=m.group(4))
        elif m := LAW_RE.match(s):
            state["law"] = m.group(1)
        elif s == "BGM on GST":
            pass
        elif PAGE_NO_RE.match(s) and page_no is None:
            page_no = int(s)
        elif s.startswith("Goods and Services Tax (Compensation to States)"):
            state.update(law="GST Compensation", chapter="comp", chapter_title=s,
                         sec_lo="1", sec_hi="14", rule_lo=None, rule_hi=None)
        else:
            break
        i += 1
    return lines[i:], page_no


def _norm(t: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\d+\[|\[|\]|\*", "", t.lower()))[:28]


def _classify_statute_head(num: str, title: str, state: dict) -> str | None:
    """Is 'num.' the start of a section or of a rule? Uses the chapter's opening list of
    sections and rules (titles), then the Sec./Rule ranges in the page header."""
    outline = state.get("outline", {"act": {}, "rules": {}})
    outline = {k: {n: _norm(v) for n, v in d.items()} for k, d in outline.items()}
    t = _norm(title)
    matches = [k for k in ("act", "rules")
               if num in outline[k] and t and (outline[k][num].startswith(t[:12]) or
                                              t.startswith(outline[k][num][:12]))]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:  # same number and similar title: take the longer common prefix
        def common(a, b):
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            return n
        return max(matches, key=lambda k: common(outline[k][num], t))
    if num in outline["act"] or num in outline["rules"]:
        return None  # number is listed but the title doesn't match: a list item, not a heading
    seen = state.setdefault("seen", {"act": set(), "rules": set()})
    if _in(num, state.get("sec_lo"), state.get("sec_hi")) and num not in seen["act"]:
        return "act"
    if _in(num, state.get("rule_lo"), state.get("rule_hi")) and num not in seen["rules"]:
        return "rules"
    return None


def _split(text: str, max_chars: int, overlap: int) -> list[str]:
    """Pack whole lines (after _clean a line is a sentence group or clause) into chunks of up to
    max_chars. Very long lines are cut at sentence ends. The last line of a chunk is repeated at
    the start of the next one when it is short enough, so a clause is not cut off from its context."""
    lines: list[str] = []
    for line in (l.strip() for l in text.split("\n")):
        while len(line) > max_chars:
            cut = line.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 3 else max_chars
            lines.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            lines.append(line)
    out, cur = [], []
    for line in lines:
        if cur and sum(len(x) + 1 for x in cur) + len(line) > max_chars:
            out.append("\n".join(cur))
            cur = [cur[-1]] if len(cur[-1]) <= overlap else []
        cur.append(line)
    if cur and (not out or len("\n".join(cur)) > len(cur[0]) + 1):
        out.append("\n".join(cur))
    return out


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    # join lines broken in the middle of a sentence; keep breaks before (1), (a), 1[, bullets
    text = re.sub(r"(?<![.:;\n])\n(?!\(|\d+\[|[•\u2022]|\n|Provided|Explanation)", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def build_bgm_chunks(data: bytes, filename: str, as_on: date | None,
                     publisher: str = "ICAI", url: str = "") -> tuple[str, list]:
    from ingest import Chunk, extract_pages  # late import avoids a circular import

    doc_id = hashlib.sha1(data).hexdigest()[:12]
    vol = "II" if re.search(r"(?i)vol(ume)?[_\s-]*(ii|2)\b", filename) else "I"
    state: dict = {"law": "CGST", "seen": {"act": set(), "rules": set()}}
    mode = "skip"            # skip | outline | statute | commentary | mcq
    outline_list, outline_num = "act", None
    unit = None              # current unit being collected
    units: list[dict] = []

    def start(kind, law, section, title, page, sub=""):
        nonlocal unit
        unit = {"last_page": page, "kind": kind, "law": law, "section": section, "title": title.strip(" .-\u2014[]"),
                "page": page, "sub": sub, "chapter": state.get("chapter_title", ""), "lines": []}
        units.append(unit)

    # pass 1: read every page's running header. A chapter's opening page has no header, so it
    # borrows the chapter, section/rule ranges and law from the next page that has one.
    pages = []
    for _, text in extract_pages(data, ocr=False):
        info: dict = {}
        body, page_no = _strip_header(text.split("\n"), info)
        opening = any(CHAPTER_OPEN_RE.match(l.strip()) for l in text.split("\n")[:3])
        pages.append((body, page_no, info, opening))
    nxt: dict = {}
    for i in range(len(pages) - 1, -1, -1):
        body, page_no, info, opening = pages[i]
        if info.get("chapter"):
            # even pages carry no law name: take it from the next page of the same chapter
            if not info.get("law") and nxt.get("chapter") == info["chapter"] and nxt.get("law"):
                info["law"] = nxt["law"]
            nxt = info
        elif opening or page_no is None:
            pages[i] = (body, page_no, {**nxt, "borrowed": True}, opening)

    # pages without a printed number (chapter openings) get the next page's number minus one
    guess = [0] * len(pages)
    for i in range(len(pages) - 2, -1, -1):
        guess[i] = (pages[i + 1][1] - 1) if pages[i + 1][1] else max(guess[i + 1] - 1, 0)

    for idx, (body, page_no, info, opening) in enumerate(pages):
        if page_no is None and not opening and mode == "skip":
            continue                              # front matter and contents
        if opening:
            mode, unit = "outline", None
            state["outline"] = {"act": {}, "rules": {}}
            outline_list, outline_num = "act", None
        if info.get("chapter") and info["chapter"] != state.get("chapter"):
            state["seen"] = {"act": set(), "rules": set()}
        state.update({k: v for k, v in info.items() if k not in ("seen", "borrowed")})
        if not info.get("rule_lo") and info.get("chapter"):
            state.update(rule_lo=None, rule_hi=None)
        page = page_no or guess[idx]
        law = state.get("law", "CGST")
        k = 0
        while k < len(body):
            s = body[k].strip()
            k += 1
            if not s:
                if unit is not None and mode in ("statute", "commentary"):
                    unit["lines"].append("")
                continue
            if STATUTE_START_RE.match(s):
                mode, unit = "statute", None
                continue
            if mode == "outline":
                if s in ("Sections", "Section"):
                    outline_list, outline_num = "act", None
                elif s in ("Rules", "Rule"):
                    outline_list, outline_num = "rules", None
                elif m := STATUTE_HEAD_RE.match(s):
                    outline_num = _head(m)[0]
                    # two-column list: on continuation pages trust the header ranges
                    in_s = _in(outline_num, state.get("sec_lo"), state.get("sec_hi"))
                    in_r = _in(outline_num, state.get("rule_lo"), state.get("rule_hi"))
                    if in_s != in_r:
                        outline_list = "act" if in_s else "rules"
                    state["outline"][outline_list][outline_num] = _head(m)[1]
                elif outline_num and not re.match(r"^\d+\s", s):  # title wraps; skip footnotes
                    state["outline"][outline_list][outline_num] += " " + s
                if outline_num:
                    o = state["outline"][outline_list]
                    o[outline_num] = o[outline_num][:200]
                continue
            if RELATED_RE.match(s):
                # cross-reference table; text after it until the next "73.1." heading is
                # commentary too, so keep it under the last section seen
                last_sec = next((u["section"] for u in reversed(units) if u["kind"] == "act"), "")
                mode = "commentary"
                start("commentary", law, last_sec, "Related provisions and notes", page,
                      "Related provisions and notes")
                continue
            if m := COMMENT_HEAD_RE.match(s):
                sec, sub = m.group(1), m.group(3).strip()
                if _in(sec, state.get("sec_lo"), state.get("sec_hi")) or state.get("chapter") == "comp":
                    if re.match(r"(?i)mcqs?\b", sub):
                        mode, unit = "mcq", None
                        continue
                    mode = "commentary"
                    start("commentary", law, sec, sub, page, f"{sec}.{m.group(2)} {sub}")
                    continue
            if mode == "mcq":
                continue
            if mode == "statute" and (m := STATUTE_HEAD_RE.match(s)):
                num, rest = _head(m)
                rest = rest.strip()
                if not rest and k < len(body):           # "16." with title on the next line
                    rest = body[k].strip()
                kind = _classify_statute_head(num, rest, state)
                if kind and re.sub(r"^\d{0,3}\[", "", rest)[:1].isupper():
                    state["seen"][kind].add(num)
                    start(kind, law, num, re.split(r"\.\s*[\u2014\u2013-]|\.\s*\(1\)", rest)[0][:150],
                          page)
                    unit["lines"].append(s)
                    continue
            if mode == "skip" or unit is None:
                continue
            if unit.get("last_page") != page:   # mark page changes so each chunk knows its page
                unit["lines"].append(f"\n{PAGE_MARK}{page}{PAGE_END}\n")
                unit["last_page"] = page
            unit["lines"].append(body[k - 1])

    chunks: list = []
    parts: dict[tuple, int] = {}
    as_on_s = as_on.isoformat() if as_on else ""
    for u in units:
        text = _clean("\n".join(u["lines"]))
        if len(text) < 40:
            continue
        if u["kind"] == "commentary":
            header = (f"ICAI BGM commentary on {u['law']} Act, Section {u['section']} "
                      f"({u['chapter']}) - {u['sub'] or u['title']}")
        else:
            word = "Section" if u["kind"] == "act" else "Rule"
            law_name = f"{u['law']} Rules" if u["kind"] == "rules" else f"{u['law']} Act"
            note = "(text as in ICAI BGM on GST)"
            if u["kind"] == "act" and u["section"] == "2":
                note = "(definitions as in ICAI BGM on GST, with ICAI notes under each definition)"
            header = f"{law_name} {word} {u['section']} - {u['title']} {note}"
        cur_page = u["page"]
        for piece in _split(text, settings.chunk_chars, settings.chunk_overlap):
            marks = list(MARK_RE.finditer(piece))
            # the chunk starts on cur_page unless a marker comes before any real text
            start_page = int(marks[0].group(1)) if marks and not piece[:marks[0].start()].strip() \
                else cur_page
            if marks:
                cur_page = int(marks[-1].group(1))
            piece = MARK_RE.sub(" ", piece).strip()
            piece = re.sub(r"[ ]{2,}", " ", piece)
            if len(piece) < 40:
                continue
            key = (u["kind"], u["law"], u["section"])
            j = parts.get(key, 0)
            parts[key] = j + 1
            chunks.append(Chunk(text=f"{header}\n{piece}", metadata={
                "doc_id": doc_id, "source": filename, "kind": u["kind"], "doc_kind": "commentary",
                "law": u["law"], "section": u["section"],
                "title": (u["sub"] or u["title"])[:150], "page": start_page, "part": j,
                "volume": vol, "chapter": u["chapter"][:80],
                "as_on": as_on_s, "publisher": publisher, "url": url,
            }))
    return doc_id, chunks
