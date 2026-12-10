"""Automatic checks on what the model extracted from a notice (no AI involved).

The model reads the notice; this file checks the reading against the notice's own text:
- dates are turned into YYYY-MM-DD; a missing reply date is taken from "on or before <date>"
- the GSTIN must be a valid GSTIN printed on the notice
- every allegation's tax amount must be printed on the notice, and IGST + CGST + SGST must
  add up to it
- the allegation amounts must add up to the notice's total, and the number of allegations
  carrying tax must match the number of table rows carrying tax
Problems are returned as plain sentences. The agent sends them back to the model once
("re-read the table") and shows anything still wrong to the CA as an extraction warning."""
import re
from datetime import date

GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
NUM_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?(?![\d,])|(?<![\d.,/])\d{3,}(?:\.\d{1,2})?(?![\d,/])")
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                      "august", "september", "october", "november", "december"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
DATE_RE = re.compile(r"\b(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4})\b")


def parse_amount(s) -> float | None:
    """'2,24,000.00' / '224000' / OCR '38.250.00' -> 224000.0 / 38250.0"""
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s or "").strip().replace(" ", "").replace("₹", "").replace("Rs.", "").replace("Rs", "")
    if not s or not re.search(r"\d", s):
        return None
    if s.count(".") > 1:  # OCR read the thousands commas as dots: keep only the last as decimal
        head, _, dec = s.rpartition(".")
        s = head.replace(".", "") + ("." + dec if len(dec) <= 2 else dec)
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def amounts_in(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.finditer(text or ""):
        v = parse_amount(m.group(0))
        if v is not None and v >= 100:
            out.add(round(v, 2))
    return out


def inr(x) -> str:
    """Indian number format: 316250 -> '3,16,250.00'."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "________"
    neg = v < 0
    whole, dec = f"{abs(v):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return ("-" if neg else "") + whole + "." + dec


def to_iso(value) -> str:
    """Accepts YYYY-MM-DD, DD-MM-YYYY, DD/MM/YYYY, '12 October 2026'. Returns '' if unclear."""
    s = str(value or "").strip()
    if not s:
        return ""
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    candidates = []
    if m:
        candidates.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    m = DATE_RE.search(s)
    if m:
        candidates.append((int(m.group(3)), int(m.group(2)), int(m.group(1))))
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})", s)
    if m and m.group(2).lower() in MONTHS:
        candidates.append((int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))))
    for y, mo, d in candidates:
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            continue
    return ""


def dmy(value) -> str:
    iso = to_iso(value)
    return f"{iso[8:10]}-{iso[5:7]}-{iso[0:4]}" if iso else (str(value) if value else "________")


def reply_due_from_text(text: str) -> str:
    flat = re.sub(r"\s+", " ", text or "")
    for pat in (r"on\s*or\s*before\s*:?\s*(\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{4})",
                r"(?:last|due)\s*date[^0-9]{0,40}(\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{4})"):
        m = re.search(pat, flat, re.I)
        if m:
            return to_iso(m.group(1))
    return ""


def _col(header: list[str], *names) -> int | None:
    for i, h in enumerate(header):
        if any(n in h.lower() for n in names):
            return i
    return None


def table_rows(tables: list[list[list[str]]]) -> tuple[list[dict], float | None]:
    """Demand-table rows with their amounts, and the table's total if it has a total row.
    -> ([{"text", "total", "igst", "cgst", "sgst"}], total)"""
    rows, total = [], None
    demand_words = ("section", "rule", "grounds", "description", "discrepancy", "particulars", "issue")
    demand = [t for t in tables or [] if any(w in " ".join(t[0]).lower() for w in demand_words)]
    for t in (demand or tables or [])[:1]:  # the notice's main demand table (not annexure invoice lists)
        header = [h.lower() for h in t[0]]
        ti = _col(header, "total", "amount")
        if ti is None:
            continue
        cols = {k: _col(header, k) for k in ("igst", "cgst", "sgst")}
        for r in t[1:]:
            cells = r + [""] * (len(header) - len(r))
            joined = " ".join(cells)
            tot = parse_amount(re.sub(r"[^\d.,]", "", cells[ti]) or None)
            entry = {"text": joined, "total": tot,
                     **{k: parse_amount(re.sub(r"[^\d.,]", "", cells[i]) or None) if i is not None else None
                        for k, i in cols.items()}}
            if re.search(r"(?i)\btota[l1if]\b", " ".join(cells[:max(ti - 3, 1)]) or "") or \
                    re.match(r"(?i)\s*tota[l1if]", joined):
                total = tot if tot is not None else total
            else:
                entry["total_cell"] = cells[ti]
                rows.append(entry)
    if total is None and len(rows) >= 2:
        # OCR sometimes loses the word "Total" and merges the total line into the last row
        # (e.g. "To be computed 1,09,000.00" on the interest row). An amount in the last row
        # equal to the sum of the rows above it is the notice total, not another demand.
        above = sum(r["total"] or 0 for r in rows[:-1])
        last = rows[-1]
        found = [parse_amount(m.group(0)) for m in NUM_RE.finditer(last.get("total_cell", ""))]
        if above > 0 and any(v is not None and abs(v - above) <= 1 for v in found):
            total = above
            rest = [v for v in found if v is not None and abs(v - above) > 1]
            last["total"] = rest[0] if rest else None
            if not re.search(r"[A-Za-z]{3}", last["text"]):  # the line held only the totals
                rows.pop()
    for r in rows:
        r.pop("total_cell", None)
    return rows, total


def total_from_text(text: str) -> float | None:
    best = None
    for line in (text or "").splitlines():
        if re.search(r"(?i)\btota[l1if]\b", line):
            nums = [v for v in amounts_in(line)]
            if nums:
                best = max(nums + ([best] if best else []))
    return best


def check_extraction(notice: dict, doc: dict) -> tuple[dict, list[str], list[str]]:
    """Returns (notice with safe fixes applied, problems for the model to fix, notes for the CA).
    doc = notice_reader.analyse_document(...)."""
    text = doc.get("text", "")
    n = dict(notice)
    problems, notes = [], []
    # ---- dates
    for k in ("notice_date", "reply_due_date", "tax_period_from", "tax_period_to"):
        if n.get(k):
            iso = to_iso(n[k])
            if not iso:
                notes.append(f"Could not read the date '{n[k]}' ({k.replace('_', ' ')}); CA to fill in.")
            n[k] = iso
    # the notice date must be printed on the notice (a model misread 20-10-2026 as 20-10-2020)
    printed = {to_iso(m.group(0)) for m in DATE_RE.finditer(text)} - {""}
    nd = n.get("notice_date")
    if nd and printed and nd not in printed:
        same_day = sorted(d for d in printed if d[5:] == nd[5:])
        labelled = re.search(r"(?i)\bdate[d]?\b\s*(?:of\s+(?:notice|issue))?\s*[:\-]?\s*"
                             r"(\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{4})", text)
        new = same_day[-1] if same_day else (to_iso(labelled.group(1)) if labelled else "")
        if new and new != nd:
            notes.append(f"Notice date corrected from {dmy(nd)} to {dmy(new)} as printed on the notice.")
            n["notice_date"] = new
        elif not new:
            problems.append(f"The notice date {dmy(nd)} is not printed on the notice.")
    found_due = reply_due_from_text(text)
    if found_due and n.get("reply_due_date") != found_due:
        if n.get("reply_due_date"):
            notes.append(f"Reply due date corrected from {dmy(n['reply_due_date'])} to {dmy(found_due)} "
                         "as printed on the notice ('on or before').")
        n["reply_due_date"] = found_due
    # ---- GSTIN
    printed = GSTIN_RE.findall(text.upper())
    g = re.sub(r"\s", "", str(n.get("gstin") or "")).upper()
    if printed and g not in printed:
        labelled = re.search(r"GSTIN\)?\s*[:|]?\s*(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z])", text.upper())
        new = labelled.group(1) if labelled else printed[0]
        notes.append(f"GSTIN corrected from '{g or 'blank'}' to {new} as printed on the notice.")
        g = new
    n["gstin"] = g
    # ---- amounts
    allegations = list(n.get("allegations") or [])
    in_text = amounts_in(text)
    rows, table_total = table_rows(doc.get("tables"))
    total_printed = table_total or total_from_text(text)
    alleged_sum = 0.0
    for a in allegations:
        amt = parse_amount(a.get("tax_amount")) or 0.0
        a["tax_amount"] = amt
        alleged_sum += amt
        if amt and in_text and not any(abs(amt - v) <= 1 for v in in_text):
            problems.append(f"{a.get('id')}: tax amount {inr(amt)} is not printed anywhere on the notice.")
        parts = [parse_amount(a.get(k)) for k in ("igst", "cgst", "sgst")]
        if amt and all(p is not None for p in parts) and any(parts) and abs(sum(parts) - amt) > 1:
            problems.append(f"{a.get('id')}: IGST + CGST + SGST ({inr(sum(parts))}) does not equal its tax "
                            f"amount ({inr(amt)}).")
    if total_printed and alleged_sum and abs(alleged_sum - total_printed) > 1:
        problems.append(f"The allegations add up to {inr(alleged_sum)}, but the notice's total tax is "
                        f"{inr(total_printed)}.")
    taxed_rows = [r for r in rows if r["total"]]
    taxed_allegations = [a for a in allegations if a["tax_amount"]]
    if taxed_rows and len(taxed_allegations) != len(taxed_rows):
        problems.append(f"The notice's table has {len(taxed_rows)} rows with a tax amount "
                        f"({', '.join(inr(r['total']) for r in taxed_rows)}), but {len(taxed_allegations)} "
                        "allegations with a tax amount were extracted. Each table row is one allegation.")
    if not n.get("total_demand") and total_printed:
        n["total_demand"] = total_printed
    n["allegations"] = allegations
    return n, problems, notes


def row_hints(doc: dict) -> str:
    """One line per table row with its amounts, given to the model when it has to re-read."""
    rows, total = table_rows(doc.get("tables"))
    if not rows:
        return ""
    lines = []
    for i, r in enumerate(rows, 1):
        amt = inr(r["total"]) if r["total"] else "no amount (e.g. interest to be computed)"
        lines.append(f"Row {i}: Total {amt} - {r['text'][:160]}")
    if total:
        lines.append(f"Total tax of the notice: {inr(total)}")
    return "\n".join(lines)