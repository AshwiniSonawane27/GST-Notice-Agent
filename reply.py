"""Builds the reply document (Markdown -> Word via export.py).

Everything a CA checks first - names, numbers, dates, the payment table, the prayer, the
annexure - is written by code from the extracted notice, the positions and the
reconciliation. The model writes only the "our reply" paragraphs of each issue.
That way a 7B model cannot put a wrong total, a wrong due date or an invented table in the reply."""
import re

from notice_checks import dmy, inr, parse_amount

# Where the reply is filed. Kept in one place so a CA can confirm or change it.
REPLY_FORM = {
    "ASMT-10": "FORM GST ASMT-11",
    "DRC-01": "FORM GST DRC-06",
    "DRC-01A": "Part B of FORM GST DRC-01A",
    "DRC-01B": "Part B of FORM GST DRC-01B",
    "DRC-01C": "Part B of FORM GST DRC-01C",
}
NOTICE_NAME = {
    "ASMT-10": "notice in FORM GST ASMT-10",
    "DRC-01": "show cause notice in FORM GST DRC-01",
    "DRC-01A": "intimation in Part A of FORM GST DRC-01A",
    "DRC-01B": "intimation in Part A of FORM GST DRC-01B",
    "DRC-01C": "intimation in Part A of FORM GST DRC-01C",
}
BLANK = "________"
BANNER = ("**DRAFT - prepared with AI assistance. To be reviewed and approved by a Chartered "
          "Accountant before filing.**")


def totals(results) -> dict:
    """Totals of the positions (payment table, prayer and the draft checks)."""
    t = {"alleged": 0.0, "accepted": 0.0, "contested": 0.0, "interest": 0.0, "penalty": 0.0}
    for r in results:
        p = r.position or {}
        t["alleged"] += float(parse_amount(r.allegation.get("tax_amount")) or 0)
        t["accepted"] += float(p.get("tax_accepted") or 0)
        t["contested"] += float(p.get("tax_contested") or 0)
        t["interest"] += float(p.get("interest_accepted") or 0)
        t["penalty"] += float(p.get("penalty_accepted") or 0)
    return {k: round(v, 2) for k, v in t.items()}


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(v):
        return str(v if v is not None else "").replace("|", "/").replace("\n", " ")
    out = ["| " + " | ".join(map(cell, headers)) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(map(cell, r)) + " |" for r in rows]
    return "\n".join(out)


def _money(v) -> str:
    return inr(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def df_table(df, max_rows: int = 40) -> str:
    rows = [[_money(v) for v in r] for r in df.head(max_rows).itertuples(index=False)]
    more = f"\n\n({len(df) - max_rows} more rows in the working file)" if len(df) > max_rows else ""
    return md_table([str(c) for c in df.columns], rows) + more


def records_table(items: list[dict], max_rows: int = 40) -> str:
    cols = list(dict.fromkeys(k for it in items for k in it))
    rows = [[_money(it.get(c, "")) for c in cols] for it in items[:max_rows]]
    more = f"\n\n({len(items) - max_rows} more rows in the working file)" if len(items) > max_rows else ""
    return md_table([c.replace("_", " ").title() for c in cols], rows) + more


def _clean(text: str) -> str:
    """Model prose -> reply prose: no [S#] markers, no headings it added on its own."""
    text = re.sub(r"\s*\[S\d+\](?:\s*,\s*\[S\d+\])*", "", str(text or ""))
    text = re.sub(r"(?m)^#+\s.*$", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _fallback_para(pos: dict) -> str:
    p = pos.get("position")
    base = _clean(pos.get("reasoning") or "")
    if p == "accept":
        lead = "We accept the discrepancy and are paying the tax with applicable interest."
    elif p == "contest":
        lead = "We respectfully submit that the proposed demand is not sustainable."
    elif p == "partial":
        lead = "We accept the discrepancy in part, as explained below."
    else:
        lead = "Our submissions on this issue will follow. [CA to complete]"
    return f"{lead} {base}".strip()


def ca_notes(notice: dict, results) -> list[str]:
    notes = []
    if notice.get("reply_due_date"):
        notes.append(f"Reply / payment due on or before **{dmy(notice['reply_due_date'])}**.")
    for w in notice.get("extraction_warnings") or []:
        notes.append(f"Extraction check: {w} - compare with the notice before filing.")
    for w in notice.get("extraction_notes") or []:
        notes.append(w)
    grouped: dict[str, list[str]] = {}  # the same warning on several issues is listed once
    for r in results:
        aid = r.allegation.get("id")
        pos = r.position or {}
        items = (["Low confidence - verify the position."]
                 if str(pos.get("confidence", "")).lower() == "low" else [])
        items += [str(q) for q in pos.get("open_questions") or []] + [str(w) for w in r.warnings or []]
        for it in items:
            ids = grouped.setdefault(it, [])
            if aid not in ids:
                ids.append(aid)
    all_ids = [r.allegation.get("id") for r in results]
    for it, ids in grouped.items():
        who = "All issues" if len(all_ids) > 1 and ids == all_ids else ", ".join(map(str, ids))
        notes.append(f"{who}: {it}")
    seen, out = set(), []
    for n in notes:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out[:30]


DOC_WORDS = ("copy", "copies", "invoice", "certificate", "ledger", "statement", "order", "challan",
             "letter", "proof", "agreement", "register", "receipt", "bill", "contract", "declaration",
             "affidavit", "confirmation", "bank", "e-way", "eway", "report", "working", "calculation")
NOT_DOC = re.compile(r"(?i)\bminus\b|\bequal\b|\bfigures?\b|\bmatched\b|_|\boutput tax\b")


def issue_paragraph(a: dict, pos: dict, model_text) -> str:
    """'Our reply' text. Accepted issues and interest-only rows get a fixed paragraph (no legal
    argument is needed to accept, and a small model's legal wording there is often wrong).
    Contested/partly accepted issues use the model's paragraphs."""
    tax = float(parse_amount(a.get("tax_amount")) or 0)
    cited = a.get("sections_cited") or "the provisions cited in the notice"
    if not tax:
        return (f"Interest under {cited} is consequential to the tax. Interest on the tax accepted in this "
                "reply will be computed from the relevant date up to the date of payment and paid through "
                "FORM GST DRC-03. No interest is payable on the tax contested.")
    if pos.get("position") == "accept":
        return (f"We have examined the above allegation with our records. We accept the proposed tax of "
                f"Rs. {inr(tax)} under {cited} and are paying the same along with applicable interest "
                "through FORM GST DRC-03.")
    return _clean(model_text) if model_text else _fallback_para(pos)


def supporting_docs(pos: dict, details: set) -> list[str]:
    out = []
    for e in pos.get("evidence") or []:
        e = str(e).strip().rstrip(".")
        if not e or e in details or NOT_DOC.search(e) or re.search(r"(?i)supplier gstin\s*:|\binvoices?\s*:", e):
            continue
        if not any(w in e.lower() for w in DOC_WORDS) and not re.search(r"(?i)gstr|drc|asmt", e):
            continue
        if len(e.split()) <= 3 and not e.lower().startswith(("copy", "copies")):
            e = f"Copy of {e}"
        out.append(e)
    return out


def build_reply(notice: dict, results, paras: dict, recon: dict) -> str:
    nt = notice.get("notice_type", "")
    form = REPLY_FORM.get(nt, "reply to the notice")
    t = totals(results)
    ref, ndate = notice.get("reference_no") or BLANK, dmy(notice.get("notice_date"))
    period = f"{dmy(notice.get('tax_period_from'))} to {dmy(notice.get('tax_period_to'))}"
    section = notice.get("section_invoked") or BLANK
    what = NOTICE_NAME.get(nt, "notice")
    L = [BANNER, ""]

    notes = ca_notes(notice, results)
    if notes:
        L += ["## Notes for the CA (delete this section before filing)", ""]
        L += [f"- {n}" for n in notes] + [""]

    L += [f"# Reply in {form}", "",
          "**To,**", "The Proper Officer", str(notice.get("officer") or BLANK), "",
          md_table(["Particulars", "Details"], [
              ["Reference No. of the notice", ref],
              ["Date of the notice", ndate],
              ["GSTIN", notice.get("gstin") or BLANK],
              ["Legal name", notice.get("taxpayer_name") or BLANK],
              ["Tax period", period],
              ["Section invoked in the notice", section],
              ["Tax proposed in the notice (Rs.)", inr(t["alleged"]) if t["alleged"] else BLANK]]), "",
          f"**Subject:** Reply to the {what} Ref. No. {ref} dated {ndate} issued under {section} "
          f"for the period {period}.", "",
          "Respected Sir/Madam,", "",
          "## 1. Preliminary submissions", "",
          f"1. We refer to the above {what}. Our issue-wise reply is given below.",
          "2. The submissions are made on the basis of the records available with us. We reserve the "
          "right to add to, alter or modify these submissions and to produce further documents.",
          "3. We request an opportunity of personal hearing before any adverse view is taken.", "",
          "## 2. Issue-wise reply", ""]

    for n, r in enumerate(results, 1):
        a, pos = r.allegation, r.position or {}
        aid = a.get("id")
        text = issue_paragraph(a, pos, paras.get(aid))
        decision = {"accept": "Accepted", "contest": "Contested", "partial": "Partly accepted"}.get(
            pos.get("position"), "CA to decide")
        issue = str(a.get("issue") or BLANK)
        head = issue if len(issue) <= 110 else issue[:107].rsplit(" ", 1)[0] + "..."
        tax = float(parse_amount(a.get("tax_amount")) or 0)
        L += [f"### Issue {n}: {head}", "",
              f"**Allegation in the notice:** {issue}", "",
              f"Provisions cited: {a.get('sections_cited') or 'as stated in the notice'} | "
              f"Tax proposed: Rs. {inr(tax) if tax else 'nil (consequential)'}", ""]
        if a.get("details"):
            L += [f"Details in the notice: {a['details']}", ""]
        L += ["**Our reply:**", "", text, ""]
        comp = _clean(pos.get("computation") or "")
        if comp and pos.get("position") != "accept" and tax:
            L += [f"**Computation:** {comp}", ""]
        if tax:
            L += [f"**Conclusion:** {decision} - tax accepted Rs. {inr(pos.get('tax_accepted'))}, "
                  f"tax contested Rs. {inr(pos.get('tax_contested'))}.", ""]
        else:
            L += ["**Conclusion:** Interest, if any, is consequential: it is paid on the tax accepted above "
                  "up to the date of payment, and is not payable on the tax contested.", ""]

    L += ["## 3. Amounts accepted and paid", ""]
    if t["accepted"] > 0:
        rows = [[r.allegation.get("id"), inr((r.position or {}).get("tax_accepted"))]
                for r in results if (r.position or {}).get("tax_accepted")]
        L += [md_table(["Issue", "Tax accepted (Rs.)"], rows + [["**Total tax**", f"**{inr(t['accepted'])}**"]]), "",
              md_table(["Head", "Amount (Rs.)"], [
                  ["Tax", inr(t["accepted"])],
                  ["Interest", inr(t["interest"]) if t["interest"] else f"{BLANK} (to be computed up to the date of payment)"],
                  ["Penalty", inr(t["penalty"]) if t["penalty"] else f"{BLANK} (if applicable)"]]), "",
              f"The above amounts are being paid through FORM GST DRC-03 (ARN: {BLANK}, dated {BLANK})"
              + (", and the payment is intimated in Part B of FORM GST DRC-01A." if nt == "DRC-01A" else "."), ""]
    else:
        L += ["No amount is accepted, for the reasons given above.", ""]

    L += ["## 4. Prayer", "", "In view of the above, we request your good self to:"]
    k = 1
    if t["accepted"] > 0:
        L.append(f"{k}. take on record the payment of tax of Rs. {inr(t['accepted'])} with applicable "
                 "interest through FORM GST DRC-03 and conclude the proceedings to that extent;")
        k += 1
    if t["contested"] > 0:
        L.append(f"{k}. drop the proposed demand of tax of Rs. {inr(t['contested'])}, with the interest "
                 "and penalty proposed on it;")
        k += 1
    L += [f"{k}. grant an opportunity of personal hearing before any adverse view is taken; and",
          f"{k + 1}. pass such further order as may be deemed fit.", ""]

    L += ["## Annexure A - Reconciliation", ""]
    if recon.get("summary") is not None:
        L += ["**Period-wise summary of returns**", "", df_table(recon["summary"]), ""]
    inv = recon.get("invoices")
    if inv:
        L += [f"**Invoice-wise match of purchase register with GSTR-2B:** books {inv['books_invoices']} "
              f"invoices (ITC Rs. {inr(inv['itc_books'])}); GSTR-2B {inv['gstr2b_invoices']} invoices "
              f"(ITC Rs. {inr(inv['itc_2b'])}); matched {inv['matched']}.", ""]
        for key, title in (("in_books_not_in_2b", "In books, not in GSTR-2B"),
                           ("in_2b_not_in_books", "In GSTR-2B, not in books"),
                           ("value_mismatch", "Tax amount differs"), ("flags", "Other flags")):
            if inv.get(key):
                L += [f"**{title}**", "", records_table(inv[key]), ""]
    if not recon:
        L += [f"Returns data was not provided to the assistant. The CA to attach the reconciliation "
              f"of GSTR-1, GSTR-3B and GSTR-2B for {period}. {BLANK}", ""]

    enclosures = [f"Copy of the {what} Ref. No. {ref} dated {ndate}"]
    if recon:
        enclosures.append("Annexure A - Reconciliation")
    if t["accepted"] > 0:
        enclosures.append("Copy of FORM GST DRC-03 (payment of tax and interest)")
    details = {str(r.allegation.get("details") or "").strip() for r in results}
    for n, r in enumerate(results, 1):
        pos = r.position or {}
        if pos.get("position") in ("contest", "partial") and parse_amount(r.allegation.get("tax_amount")):
            docs = supporting_docs(pos, details)
            enclosures.append(f"Documents in support of Issue {n}: " +
                              ("; ".join(docs[:5]) if docs else f"{BLANK} [CA to list]"))
    L += ["## List of enclosures", ""] + [f"{i}. {e}" for i, e in enumerate(enclosures[:15], 1)] + [""]

    L += ["Thanking you,", "", "Yours faithfully,", "",
          f"For {notice.get('taxpayer_name') or BLANK}", "", "",
          "**Authorised Signatory**", f"Name: {BLANK}", f"Designation: {BLANK}",
          f"Date: {BLANK}", f"Place: {BLANK}"]
    return "\n".join(L)