"""The GST notice agent: read notice -> retrieve law -> reconcile -> decide position -> draft reply.
Also answers free-form questions over the knowledge base."""
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from llm import BaseLLM as LLM, file_block
from notice_checks import amounts_in as amounts_in_text, check_extraction, dmy, inr, parse_amount, row_hints
from reply import REPLY_FORM, build_reply, totals  # noqa: F401 (re-exported)
from rag import Hit, KnowledgeBase, parse_refs, version_warnings
from tracing import span

CATEGORIES = {
    "ITC_3B_EXCEEDS_2B": "ITC claimed in GSTR-3B exceeds GSTR-2B",
    "SUPPLIER_DEFAULT": "Supplier registration cancelled or supplier did not pay tax",
    "ITC_TIME_BARRED": "ITC claimed after the Section 16(4) time limit",
    "OUTWARD_1_VS_3B": "Outward tax in GSTR-1 does not match GSTR-3B",
    "EWAY_BILL": "E-way bill values do not match returns",
    "ITC_REVERSAL": "Rule 37 / Rule 42 / Rule 43 reversal not made",
    "INTEREST_50": "Interest due under Section 50",
    "OTHER": "Other",
}

GROUNDING = """Rules you must follow:
- Use only the law text in SOURCES. Cite it as [S1], [S2]. Never cite a section, rule,
  notification, circular or case law that is not in SOURCES.
- If the law you need is not in SOURCES, say "Not found in knowledge base - CA to verify".
- SOURCES may hold a base Act/Rules text plus amending Acts or notifications. Apply the
  amendments to the base text in date order and say which version applied to the tax
  period. If an amendment's effective date is unclear, flag it for the CA.
- Sources marked COMMENTARY are the ICAI Background Material on GST: an explanation of the law,
  not the law. Base the legal position on the Act/Rules text; use commentary to interpret it.
  Case laws, circulars or notifications that appear only inside commentary may be cited as
  "(as noted in ICAI Background Material - CA to verify the original)".
- Use only numbers from the notice and the RECONCILIATION. Show the arithmetic.
- Missing returns data is never by itself a reason to contest a demand. Decide on the facts
  stated in the notice and the law; list the documents the CA should check.
- If the facts are insufficient, say what document or data is needed instead of guessing.
- This is decision support for a Chartered Accountant, not final advice."""


def _d(s: str | None) -> date | None:
    try:
        return date.fromisoformat(s) if s else None
    except ValueError:
        return None


def format_sources(hits: list[Hit], max_chars: int = 3200, budget: int = 22000) -> str:
    """Numbered sources for the prompt. Each passage up to max_chars (merged neighbouring chunks
    of a section can be long; cutting them at 1,500 characters dropped the clause that held the
    answer). Stops adding passages when the total reaches the budget."""
    out, used = [], 0
    for i, h in enumerate(hits, 1):
        text = h.text if len(h.text) <= max_chars else h.text[:max_chars] + " [...]"
        block = f"[S{i}] {h.label}\n{text}"
        if out and used + len(block) > budget:
            break
        out.append(block)
        used += len(block)
    return "\n\n".join(out)


VALID_POSITIONS = ("accept", "partial", "contest")


def normalize_position(pos: dict, alleged: float) -> dict:
    """Make a position internally consistent before it is checked or drafted.
    - position must be accept / partial / contest (a 7B model sometimes writes 'low' or blank)
    - amounts are numbers, never negative, and accepted + contested = the tax alleged
    Any correction is listed under open_questions so the CA sees it."""
    pos = dict(pos or {})
    notes = []
    for k in ("tax_accepted", "tax_contested", "interest_accepted", "penalty_accepted"):
        v = parse_amount(pos.get(k))
        pos[k] = max(v, 0.0) if v is not None else 0.0
    p = str(pos.get("position") or "").strip().lower()
    acc, con = pos["tax_accepted"], pos["tax_contested"]
    if p not in VALID_POSITIONS:
        guess = "partial" if acc and con else "accept" if acc else "contest" if con else ""
        notes.append(f"Position '{p or 'blank'}' was not valid" +
                     (f"; read as '{guess}' from the amounts." if guess else "; CA to decide."))
        p = guess
    if not alleged and (acc or con):  # interest / penalty-only row: no tax to accept or contest
        notes.append("This row proposes no tax amount; tax accepted/contested set to 0.")
        acc = con = 0.0
    if alleged and p:
        if p == "accept" and (abs(acc - alleged) > 1 or con > 1):
            if acc or con:
                notes.append(f"Amounts set to the tax alleged ({inr(alleged)}) for an 'accept' position.")
            acc, con = alleged, 0.0
        elif p == "contest" and (abs(con - alleged) > 1 or acc > 1):
            if acc or con:
                notes.append(f"Amounts set to the tax alleged ({inr(alleged)}) for a 'contest' position.")
            acc, con = 0.0, alleged
        elif p == "partial" and abs(acc + con - alleged) > 1:
            if 0 < acc < alleged:
                con = alleged - acc
                notes.append(f"Contested amount recomputed as tax alleged minus accepted ({inr(con)}).")
            elif 0 < con < alleged:
                acc = alleged - con
                notes.append(f"Accepted amount recomputed as tax alleged minus contested ({inr(acc)}).")
            else:
                notes.append("Partial position without a usable split of the tax: CA to fix the amounts.")
    pos.update(position=p, tax_accepted=round(acc, 2), tax_contested=round(con, 2))
    comp = str(pos.get("computation") or "")
    if not re.search(r"\d", comp) or "step-by-step" in comp.lower() or "step by step" in comp.lower():
        pos["computation"] = ""  # the model copied the instruction instead of doing the arithmetic
    pos["open_questions"] = [q for q in (pos.get("open_questions") or [])
                             if str(q).strip() and not re.fullmatch(
                                 r"(?i)\W*(none|nil|n/?a|no open questions?|no questions?)\W*", str(q).strip())]
    if notes:
        pos["open_questions"] = list(pos.get("open_questions") or []) + notes
        pos["auto_corrections"] = notes
    return pos


CONFIRMING_FLAGS = ("cancel", "suspend", "time-barred", "time barred", "not filed", "non-filer")
GSTIN_PAT = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")


def confirming_flags(allegation: dict, recon_text: str) -> list[tuple[str, str, float]]:
    """Reconciliation flags that CONFIRM this allegation: a flag line (supplier cancelled /
    suspended / ITC time-barred ...) for a supplier GSTIN or invoice number the allegation names.
    -> [(gstin, invoice_no, tax)], one entry per invoice."""
    text = json.dumps(allegation).upper()
    out, seen = [], set()
    for line in (recon_text or "").splitlines():
        low = line.lower()
        if not any(w in low for w in CONFIRMING_FLAGS):
            continue
        g = GSTIN_PAT.search(line.upper())
        if not g:
            continue
        rest = line[g.end():].split()
        inv = rest[0] if rest else ""
        named = g.group(0) in text or (len(inv) >= 3 and inv.upper() in text)
        nums = re.findall(r"\d[\d,]*\.?\d*", line[g.end():])
        tax = parse_amount(nums[-1]) if nums else None
        if named and tax and (g.group(0), inv) not in seen:
            seen.add((g.group(0), inv))
            out.append((g.group(0), inv, float(tax)))
    return out


def flagged_suppliers(allegation: dict, recon_text: str) -> set[str]:
    return {g for g, _inv, _tax in confirming_flags(allegation, recon_text)}


def recon_supports_notice(pos: dict, allegation: dict, recon_text: str) -> dict:
    """The client's own reconciliation confirms the notice for some invoices of this allegation
    (supplier cancelled/suspended, ITC time-barred ...), so contesting those needs evidence the
    agent does not have.
    RECON_GUARD=accept (default): the confirmed amount is accepted (whole allegation -> accept,
    part of it -> partial), with a note for the CA. RECON_GUARD=warn: only a warning is added."""
    if pos.get("position") not in ("contest", "partial"):
        return pos
    flags = confirming_flags(allegation, recon_text)
    if not flags:
        return pos
    alleged = float(parse_amount(allegation.get("tax_amount")) or 0)
    confirmed = round(min(sum(t for _g, _i, t in flags), alleged or 10**12), 2)
    what = ", ".join(f"{i or g} ({inr(t)})" for g, i, t in flags)
    if os.getenv("RECON_GUARD", "accept").strip().lower() != "accept" or not alleged:
        q = (f"Your reconciliation flags {what} as cancelled/suspended/time-barred, which supports the "
             "notice. Contest that part only with evidence; otherwise accept it.")
    else:
        was, old_acc = pos.get("position"), float(pos.get("tax_accepted") or 0)
        acc = max(old_acc, confirmed)
        if acc >= alleged - 1:
            pos = {**pos, "position": "accept", "tax_accepted": alleged, "tax_contested": 0.0,
                   "reasoning": (f"The client's own reconciliation confirms the notice: {what}. "
                                 "The demand is therefore accepted.")}
        elif acc > old_acc:
            pos = {**pos, "position": "partial", "tax_accepted": round(acc, 2),
                   "tax_contested": round(alleged - acc, 2)}
        else:
            return pos
        q = (f"Changed from '{was}' to '{pos['position']}' (accepted {inr(pos['tax_accepted'])}): your "
             f"reconciliation flags {what} as cancelled/suspended/time-barred, which confirms the notice. "
             "Contest that part only if the client has evidence (e.g. proof the supplier paid the tax).")
    pos["open_questions"] = list(pos.get("open_questions") or []) + [q]
    pos["confidence"] = "low"
    return pos


def later_period_note(pos: dict, allegation: dict, recon_text: str) -> dict:
    """An accepted 3B-vs-2B allegation where the reconciliation shows an invoice of the same amount
    reported in a LATER month's GSTR-2B: that part may be contestable. Shown to the CA, not changed."""
    if pos.get("position") not in ("accept", "partial"):
        return pos
    alleged_amounts = {round(v) for v in amounts_in_text(json.dumps(allegation))}
    for line in (recon_text or "").splitlines():
        if "later period" not in line.lower():
            continue
        g = GSTIN_PAT.search(line.upper())
        nums = re.findall(r"\d[\d,]*\.?\d*", line[g.end():]) if g else []
        tax = parse_amount(nums[-1]) if nums else None
        inv = line[g.end():].split()[0] if g and line[g.end():].split() else ""
        if tax and round(tax) in alleged_amounts:
            pos["open_questions"] = list(pos.get("open_questions") or []) + [
                f"Invoice {inv} ({inr(tax)}) is reflected in GSTR-2B of a later period. If the credit was "
                "claimed within the Section 16(4) time limit, this part may be contestable (interest for "
                "the timing gap may apply) - CA to decide."]
            pos["confidence"] = "low"
    return pos


SUPPORTS_NOTICE = re.compile(r"(?i)\bin violation\b|\bnot entitled\b|\btime[- ]barred\b|after the time limit|"
                             r"\bblocked\b|\bnot available\b|demand is correct|we accept")


def contradiction_note(pos: dict) -> dict:
    """A 'contest' whose own reasoning supports the notice (a small model's frequent mistake)."""
    if pos.get("position") == "contest" and SUPPORTS_NOTICE.search(str(pos.get("reasoning") or "")):
        pos["open_questions"] = list(pos.get("open_questions") or []) + [
            "The reasoning appears to support the notice although the position is 'contest' - CA to check."]
        pos["confidence"] = "low"
    return pos


@dataclass
class AllegationResult:
    allegation: dict
    hits: list[Hit] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    position: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)  # signals, judge scores, number of revisions


class NoticeAgent:
    def __init__(self, llm: LLM, kb: KnowledgeBase):
        from judge import make_judge
        from memory import Memory
        self.llm, self.kb = llm, kb
        self.judge = make_judge(llm)
        self.memory = Memory(kb)
        self.last_quality = ""  # one-line quality summary of the last answer (shown in the app)
        # Local models have smaller context windows: send fewer passages. Each passage is sent
        # whole up to chunk_chars; the total is capped by format_sources' budget.
        self.max_sources = 8 if llm.compact else 14
        self.chunk_chars = 3200 if llm.compact else 4000
        # Output length is the slowest part on a CPU: local models get tighter limits.
        self.tok = {"extract": 3000, "decide": 1500, "draft": 4000} if llm.compact else \
            {"extract": 6000, "decide": 3000, "draft": 8000}

    # ---------------------------------------------------------- step 1: read
    def extract_notice(self, data: bytes, mime: str) -> dict:
        """Read the notice with the model, then check the reading against the notice's own text
        (notice_checks.py). If amounts or allegations don't add up, the model re-reads once with
        the problems and the table rows listed. What is still wrong is shown to the CA."""
        from notice_reader import analyse_document
        system = ("You are a GST litigation assistant in India. Read the notice exactly as written. "
                  "Do not infer amounts that are not printed on the notice.")
        prompt = f"""Classify this GST notice and extract every allegation as a separate item.

How to read the notice:
- The table of grounds / discrepancies lists one allegation per numbered row. Make one
  allegation for EVERY row, in the same order, including interest or penalty rows.
- tax_amount of an allegation = the value in the Total column of THAT row (IGST + CGST + SGST
  + cess of that row). Never use a taxable value, an invoice value from an annexure, or an
  amount from another row. A row whose amount is "to be computed" has tax_amount 0.
- igst, cgst, sgst = that row's values in those columns (0 if blank).
- total_demand = the "Total" row of the table.
- Write dates as YYYY-MM-DD (the notice writes 19-11-2026 for 2026-11-19).
- reply_due_date is the date by which the reply or payment is due ("on or before ...").

Return JSON:
{{
  "notice_type": "ASMT-10 | DRC-01A | DRC-01 | DRC-01B | DRC-01C | OTHER",
  "section_invoked": "e.g. Section 61 / 73 / 74 / 74A",
  "reference_no": "", "notice_date": "YYYY-MM-DD or empty",
  "reply_due_date": "YYYY-MM-DD or empty",
  "gstin": "", "taxpayer_name": "", "officer": "",
  "tax_period_from": "YYYY-MM-DD or empty", "tax_period_to": "YYYY-MM-DD or empty",
  "allegations": [
    {{"id": "A1", "category": one of {list(CATEGORIES)},
      "issue": "the allegation in one or two plain sentences, as stated in that row",
      "sections_cited": "sections and rules exactly as cited in that row, e.g. 'Section 17(5)(a)'",
      "tax_period": "as written",
      "igst": number, "cgst": number, "sgst": number,
      "tax_amount": number, "interest_amount": number, "penalty_amount": number,
      "details": "figures, invoices or annexure references mentioned for this allegation"}}
  ],
  "total_demand": number,
  "notes": "anything unclear or illegible"
}}
Use 0 for amounts not stated. If the document is not a GST notice, return notice_type OTHER and explain in notes."""
        doc = analyse_document(data, mime)
        with span("extract_notice", mime=mime, size=len(data)) as sp:
            notice = self.llm.complete_json(system, [file_block(data, mime), {"type": "text", "text": prompt}],
                                            max_tokens=self.tok["extract"])
            notice, problems, notes = check_extraction(notice, doc)
            if problems:
                hints = row_hints(doc)
                retry = (prompt + "\n\nYOUR PREVIOUS READING:\n" + str(notice)[:3000] +
                         "\n\nAN AUTOMATIC CHECK AGAINST THE NOTICE FOUND THESE PROBLEMS - re-read the table "
                         "and return the corrected JSON:\n- " + "\n- ".join(problems) +
                         (f"\n\nTHE NOTICE'S TABLE ROWS (read automatically from the notice):\n{hints}"
                          if hints else ""))
                second = self.llm.complete_json(system, [file_block(data, mime), {"type": "text", "text": retry}],
                                                max_tokens=self.tok["extract"])
                second, problems2, notes2 = check_extraction(second, doc)
                if len(problems2) <= len(problems) and second.get("allegations"):
                    notice, problems, notes = second, problems2, notes2
                    notes = ["The notice was read twice: the first reading did not match the notice's "
                             "own amounts."] + notes
            for i, a in enumerate(notice.get("allegations") or [], 1):
                a["id"] = f"A{i}"
            notice["extraction_warnings"] = problems
            notice["extraction_notes"] = notes
            if problems:
                notice["notes"] = (str(notice.get("notes") or "") + " | CHECK THE EXTRACTION: " +
                                   " ".join(problems)).strip(" |")
            sp["output"] = {
                **{k: notice.get(k) for k in ("notice_type", "gstin", "total_demand", "reply_due_date")},
                "allegations": [(a.get("id"), a.get("tax_amount"), a.get("sections_cited"))
                                for a in notice.get("allegations") or []],
                "problems": problems, "notes": notes}
        return notice

    # ---------------------------------------------------------- step 2: law
    def retrieve_law(self, notice: dict, allegation: dict) -> tuple[list[Hit], list[str]]:
        period_end = _d(notice.get("tax_period_to"))
        cited = f"{allegation.get('sections_cited', '')} {notice.get('section_invoked', '')}"
        refs = parse_refs(cited)
        query = f"{CATEGORIES.get(allegation.get('category'), '')}. {allegation.get('issue', '')}"
        hits = self.kb.retrieve_for(query, refs, period_end)
        return hits, version_warnings(hits, refs, period_end)

    # ---------------------------------------------------------- step 4: decide
    def decide_position(self, notice: dict, res: AllegationResult, recon_text: str,
                        feedback: list[str] | None = None, previous: dict | None = None) -> dict:
        """Deliberation in one call: the model first writes its analysis (facts -> law ->
        arithmetic -> options), then the position. With feedback (from the checks or the
        judge) it revises its previous attempt (Reflexion)."""
        system = "You are a senior GST litigation consultant preparing a position for CA review.\n" + GROUNDING
        alleged = float(parse_amount(res.allegation.get("tax_amount")) or 0)
        flagged = flagged_suppliers(res.allegation, recon_text)
        flag_line = (f"RECONCILIATION FLAG FOR THIS ALLEGATION: the client's own data flags supplier "
                     f"{', '.join(sorted(flagged))} as cancelled/suspended/time-barred. This CONFIRMS the notice.\n"
                     if flagged else "")
        past =self.memory.past_cases_text(res.allegation)
        lessons = self.memory.lessons_text(f"position {res.allegation.get('category')} {res.allegation.get('issue')}")
        revise = ""
        if feedback:
            revise = ("\n\nYOUR PREVIOUS ATTEMPT:\n" + str(previous)[:2500] +
                      "\n\nA REVIEW FOUND THESE PROBLEMS - fix every one of them:\n- " + "\n- ".join(feedback))
        prompt = f"""NOTICE: {notice.get('notice_type')} u/{notice.get('section_invoked')}, period \
{notice.get('tax_period_from')} to {notice.get('tax_period_to')}

ALLEGATION {res.allegation.get('id')}:
{res.allegation}

VERSION WARNINGS: {res.warnings or 'none'}
{flag_line}

RECONCILIATION:
{recon_text}

SOURCES:
{format_sources(res.hits[:self.max_sources], self.chunk_chars)}
{('PAST CASES APPROVED BY THE CA (for consistency only; the law in SOURCES governs):' + chr(10) + past) if past else ''}
{('LESSONS FROM EARLIER REVIEWS:' + chr(10) + lessons) if lessons else ''}{revise}

Work in this order inside "analysis" before deciding:
1. Facts: what the notice alleges and what the reconciliation shows (figures).
2. Law: which provision in SOURCES applies, its condition or time limit [S#].
3. Arithmetic: compute the correct liability step by step.
4. Options: what can be accepted, what can be contested, and why.
Then decide:
- "accept": the demand is correct; pay through DRC-03.
- "partial": part is correct; accept that part, contest the rest.
- "contest": the demand is not sustainable.

Return JSON:
{{"analysis": "the 4 steps above, briefly",
  "position": "accept | partial | contest",
  "tax_accepted": number, "tax_contested": number,
  "interest_accepted": number, "penalty_accepted": number,
  "computation": "the arithmetic with actual figures (e.g. 7.5% x 5,10,000 = 38,250), or empty",
  "reasoning": "why, in plain language, citing [S#]",
  "legal_basis": [{{"source": "S1", "point": "what this provision establishes"}}],
  "evidence": ["documents to attach as annexures"],
  "open_questions": ["facts the CA must confirm"],
  "confidence": "high | medium | low"}}
Rules:
- Use only THIS allegation's tax ({inr(alleged)}). Never use the notice total or another row's amount.
- tax_accepted + tax_contested must equal {inr(alleged)} exactly.
- Decide on the facts stated in the notice and the law in SOURCES. Contest only when there is a
  legal ground in SOURCES (time limit, condition not applicable, wrong section, double demand) or
  the reconciliation figures contradict the notice. If the notice's facts, if true, make the
  demand correct under the law, accept it.
- How to read the reconciliation (when provided):
  * "Supplier registration cancelled/suspended", "not in GSTR-2B" or "ITC possibly time-barred
    u/s 16(4)" for an invoice of this allegation -> supports the notice for that invoice: accept it.
  * "Tax amount differs" -> the difference (books minus GSTR-2B) is payable: accept the difference.
  * "Reflected in GSTR-2B of a later period" -> the supplier did report the invoice; the credit is
    available if claimed within the Section 16(4) time limit, so that invoice's amount can be
    contested (interest for the timing gap may still apply). Use "partial" when only part of the
    allegation is explained this way.
  * A shortfall of output tax in one month matched by an equal excess in a later month -> the tax
    was paid late, not short: contest the tax (interest for the delay may still apply).
- A reconciliation that matches (GSTR-3B = GSTR-2B, invoices matched) does NOT answer an
  allegation that the supplier did not pay the tax, was cancelled, or that the goods are blocked
  credit. Reconciliation flags that confirm the notice's facts support accepting.
- The reasoning must argue FOR the position you chose. Do not copy wording from these instructions.
- Missing reconciliation data is NOT a ground to contest. In that case decide on the notice and
  the law, set confidence to "low", and list in open_questions the documents the CA must check.
- Every point in legal_basis must name a source like "S1"; cite the same [S#] in reasoning.
- Interest/penalty: fill interest_accepted and penalty_accepted only with figures printed on the
  notice or computed in "computation"; otherwise 0."""
        with span("decide_position", allegation=res.allegation.get("id"), revision=bool(feedback)) as sp:
            pos = self.llm.complete_json(system, prompt, max_tokens=self.tok["decide"] + 500)
            pos = normalize_position(pos, alleged)
            pos = recon_supports_notice(pos, res.allegation, recon_text)
            pos = contradiction_note(pos)
            pos = later_period_note(pos, res.allegation, recon_text)
            sp["output"] = {k: pos.get(k) for k in ("position", "tax_accepted", "tax_contested", "confidence")}
        return pos

    # ---------------------------------------------------------- full pipeline
    def analyse(self, data: bytes, mime: str, recon: dict,
                progress: Callable[[str], None] = lambda s: None) -> dict:
        """Runs the notice workflow graph (graph.py): extract -> for each allegation:
        retrieve -> decide -> check (signals + judge) -> revise if needed -> draft -> check."""
        from graph import run_notice
        return run_notice(self, data, mime, recon, progress)

    # ---------------------------------------------------------- step 5: draft
    def draft_reply(self, notice: dict, results: list[AllegationResult], recon_text: str,
                    feedback: list[str] | None = None, previous: str = "", recon: dict | None = None) -> str:
        """The reply is assembled by code; the model writes only the 'our reply' paragraphs of each
        issue. Header, dates, amounts, payment table, prayer, annexure, enclosures and signature
        come straight from the extracted notice, the positions and the reconciliation, so they
        cannot be invented or mis-added."""
        unique: dict = {}
        for r in results:
            for h in r.hits:
                unique.setdefault(h.key, h)
        all_hits = list(unique.values())[:30]
        issues = "\n\n".join(
            f"{r.allegation.get('id')}: {r.allegation.get('issue')} | sections cited: "
            f"{r.allegation.get('sections_cited')} | tax alleged {inr(r.allegation.get('tax_amount'))}\n"
            f"OUR POSITION: {r.position.get('position')} - accepted {inr(r.position.get('tax_accepted'))}, "
            f"contested {inr(r.position.get('tax_contested'))}\nREASONING: {r.position.get('reasoning')}\n"
            f"COMPUTATION: {r.position.get('computation')}\nLEGAL BASIS: {r.position.get('legal_basis')}"
            for r in results)
        system = ("You draft formal replies to GST notices in the style used by Indian tax practitioners: "
                  "respectful, precise, issue-wise.\n" + GROUNDING)
        prompt = f"""Write the "our reply" paragraphs for each issue of a reply to {notice.get('notice_type')} \
issued u/{notice.get('section_invoked')} for {dmy(notice.get('tax_period_from'))} to {dmy(notice.get('tax_period_to'))}.

ISSUES AND THE POSITIONS APPROVED FOR THE REPLY:
{issues}

RECONCILIATION:
{recon_text}

SOURCES:
{format_sources(all_hits[:self.max_sources * 2], self.chunk_chars // 2)}

For each issue write 1-3 formal paragraphs in the first person plural ("we submit that ...") that
follow the POSITION exactly: same accept/partial/contest decision and the same amounts.
- accept: acknowledge the discrepancy and state that the tax is being paid with applicable interest.
- contest: give the legal ground and the facts; cite law as the provision name
  (e.g. "Section 16(2) of the CGST Act") and only provisions that appear in SOURCES.
- partial: say what is accepted and why the rest is not payable.
Do not write headings, the amounts table, a prayer or a signature - those are added separately.
Use only amounts given above. Use ________ for facts not known.
Return JSON: {{{", ".join(f'"{r.allegation.get("id")}": "paragraphs"' for r in results)}}}"""
        if feedback:
            prompt += ("\n\nYOUR PREVIOUS DRAFT:\n" + previous[:6000] +
                       "\n\nA REVIEW FOUND THESE PROBLEMS - fix them in the paragraphs:\n- " +
                       "\n- ".join(feedback))
        with span("draft_reply", revision=bool(feedback)) as sp:
            paras = {}
            if results:
                try:
                    paras = self.llm.complete_json(system, prompt, max_tokens=self.tok["draft"])
                except Exception as e:
                    sp["error"] = str(e)[:200]
            text = build_reply(notice, results, paras if isinstance(paras, dict) else {}, recon or {})
            sp["output"] = {"chars": len(text), "issues_written": sorted(k for k in paras if paras.get(k))}
        return text

    # ---------------------------------------------------------- Q&A
    def plan_queries(self, question: str) -> dict:
        """Query planning (a bounded ReAct 'think -> act' step): rewrite the question into
        search queries and the provisions likely involved, before searching."""
        system = ("You plan searches in Indian GST law (CGST/IGST Acts and Rules, ICAI commentary). "
                  "Do not answer the question.")
        prompt = f"""QUESTION: {question}

Return JSON:
{{"queries": ["2-3 short search queries using the words the law itself would use"],
  "provisions": ["sections or rules likely involved, e.g. 'Section 16(4)', 'Rule 36'"]}}"""
        with span("plan_queries") as sp:
            try:
                plan = self.llm.complete_json(system, prompt, max_tokens=300)
            except Exception as e:
                plan = {"queries": [], "provisions": [], "error": str(e)[:200]}
            sp["output"] = plan
        return plan

    def retrieve_for_question(self, question: str, notice: dict | None, plan: dict | None = None):
        refs = parse_refs(question)
        extra = []
        if plan:
            extra = [q for q in plan.get("queries", []) if isinstance(q, str)][:3]
            for r in parse_refs(" ".join(map(str, plan.get("provisions", [])))):
                if r not in refs and len(refs) < 4:
                    refs.append(r)
        period_end = _d(notice.get("tax_period_to")) if notice else None
        hits = self.kb.retrieve_for(question, refs, period_end, k=8, extra_queries=extra)
        return hits, version_warnings(hits, parse_refs(question), period_end)

    def compose_answer(self, question: str, history: list[dict], notice: dict | None, hits: list[Hit],
                       warnings: list[str], feedback: list[str] | None = None, previous: str = "") -> str:
        system = ("You answer questions on Indian GST law and on the user's GST notice for a CA firm. "
                  "Answer plainly and briefly, then cite sources.\n" + GROUNDING)
        context = (f"SOURCES:\n{format_sources(hits[:self.max_sources], self.chunk_chars)}\n\n"
                   f"VERSION WARNINGS: {warnings or 'none'}")
        examples = self.memory.examples_text(question)
        if examples:
            context = f"WORKED EXAMPLES APPROVED BY THE CA (style and depth to follow):\n{examples}\n\n" + context
        if notice:
            context = f"CURRENT NOTICE (extracted): {notice}\n\n" + context
        ask = f"{context}\n\nQUESTION: {question}"
        if feedback:
            ask += ("\n\nYOUR PREVIOUS ANSWER:\n" + previous[:3000] +
                    "\n\nA REVIEW FOUND THESE PROBLEMS - write the corrected answer:\n- " + "\n- ".join(feedback))
        messages = history[-6:] + [{"role": "user", "content": ask}]
        with span("compose_answer", revision=bool(feedback)):
            return self.llm.chat(system, messages, max_tokens=2500)

    def answer(self, question: str, history: list[dict], notice: dict | None = None) -> tuple[str, list[Hit]]:
        """Runs the question graph (graph.py): plan -> retrieve -> answer -> check -> revise."""
        from graph import run_question
        out = run_question(self, question, history, notice)
        self.last_quality = out.get("quality_line", "")
        return out["reply"], out["hits"]