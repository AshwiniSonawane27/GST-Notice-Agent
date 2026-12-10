"""Quality checks ("signals") and the LLM judge.

Two levels:
1. SIGNALS - fast, deterministic checks on every answer, position and draft. No LLM, no cost:
   - every [S#] citation points to a real source; the answer cites at all
   - every Section/Rule named in the answer appears in the sources (no invented law)
   - every rupee amount in the output exists in the notice / reconciliation / sources, or is a
     sum or difference of two of them (no invented numbers)
   - position arithmetic: accepted + contested = alleged; "accept" has nothing contested ...
   - draft has the required parts (DRAFT banner, prayer, annexure, signature block)
2. LLM JUDGE - a rubric-scored review (1-5 per criterion) by the same or a separate model
   (JUDGE_MODEL). Its prompt has fixed anchors for what 1, 3 and 5 mean so scores are stable,
   and its agreement with CA labels can be measured with: python evals.py calibrate labels.csv
The agent uses the judge's critique to revise (Reflexion) - see graph.py."""
import itertools
import json
import os
import re

from rag import parse_refs

NUM_RE = re.compile(r"(?:₹|rs\.?|inr)?\s*(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)", re.I)


def _nums(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if 1900 <= v <= 2100 and "." not in m.group(1) and "," not in m.group(1):
            continue  # a year, not an amount
        if v >= 100:
            out.add(round(v, 2))
    return out


from hybrid import word_numbers as _word_numbers  # noqa: E402 (shared with BM25)


def allowed_numbers(*contexts: str, derived: bool = True) -> set[float]:
    base = set()
    for c in contexts:
        base |= _nums(c) | _word_numbers(c)
    if not derived or len(base) > 400:
        return base
    out = set(base)
    for a, b in itertools.combinations(sorted(base), 2):
        out.add(round(a + b, 2))
        out.add(round(abs(a - b), 2))
    return out


def citation_signals(text: str, n_sources: int) -> dict:
    cited = [int(x) for x in re.findall(r"\[S(\d+)\]", text or "")]
    bad = sorted({c for c in cited if c < 1 or c > n_sources})
    return {"citations": len(cited), "distinct_sources_cited": len(set(cited) - set(bad)),
            "invalid_citations": bad}


def provision_signals(text: str, hits, allowed_text: str = "") -> list[str]:
    """Sections/rules named in the output that appear nowhere in the sources.
    allowed_text: provisions named there (e.g. what the notice itself cites) may be repeated."""
    corpus = " ".join(h.text for h in hits).lower()
    tagged = {(h.meta.get("kind"), h.meta.get("section")) for h in hits}
    tagged |= set(parse_refs(allowed_text or ""))
    missing = []
    for kind, num in parse_refs(text or ""):
        word = "section" if kind == "act" else "rule"
        if (kind, num) in tagged:
            continue
        if re.search(rf"\b{word}s?\s+{re.escape(num.lower())}(?![0-9a-z])", corpus):
            continue
        missing.append(f"{'Section' if kind == 'act' else 'Rule'} {num}")
    return missing


def number_signals(text: str, allowed: set[float]) -> list[str]:
    bad = []
    for v in sorted(_nums(text)):
        if v not in allowed and not any(abs(v - a) <= 1 for a in allowed):
            bad.append(f"{v:,.2f}")
    return bad


def answer_signals(answer: str, hits, extra_context: str = "") -> dict:
    s = citation_signals(answer, len(hits))
    s["unsupported_provisions"] = provision_signals(answer, hits)
    s["unsupported_numbers"] = number_signals(
        answer, allowed_numbers(" ".join(h.text for h in hits), extra_context, derived=False))
    not_found = "not found in knowledge base" in (answer or "").lower()
    issues = []
    if s["invalid_citations"]:
        issues.append(f"Cites sources that do not exist: {s['invalid_citations']}")
    if not s["citations"] and not not_found:
        issues.append("Gives no [S#] citation for its answer.")
    if s["unsupported_provisions"]:
        issues.append(f"Names provisions not in the sources: {', '.join(s['unsupported_provisions'])}")
    if s["unsupported_numbers"]:
        issues.append(f"Uses amounts not found in the sources: {', '.join(s['unsupported_numbers'][:6])}")
    s["issues"] = issues
    s["ok"] = not issues
    return s


def position_signals(position: dict, allegation: dict, hits, context: str) -> dict:
    issues = []
    alleged = float(allegation.get("tax_amount") or 0)
    acc = float(position.get("tax_accepted") or 0)
    con = float(position.get("tax_contested") or 0)
    pos = (position.get("position") or "").lower()
    if alleged and abs(acc + con - alleged) > 1:
        issues.append(f"Accepted ({acc:,.2f}) + contested ({con:,.2f}) must equal tax alleged ({alleged:,.2f}).")
    if pos == "accept" and con > 1:
        issues.append("Position is 'accept' but some tax is contested.")
    if pos == "contest" and acc > 1:
        issues.append("Position is 'contest' but some tax is accepted.")
    if pos not in ("accept", "partial", "contest"):
        issues.append(f"Position '{pos}' is not one of accept / partial / contest.")
    text = " ".join(str(position.get(k, "")) for k in ("reasoning", "computation"))
    for x in position.get("legal_basis", []) or []:
        # legal_basis gives the source as {"source": "S1"}; count it as the citation [S1]
        src = str(x.get("source", "")) if isinstance(x, dict) else ""
        text += " " + " ".join(f"[S{n}]" for n in re.findall(r"S\s*(\d+)", src, re.I))
        text += " " + (str(x.get("point", "")) if isinstance(x, dict) else str(x))
    cit = citation_signals(text, len(hits))
    if cit["invalid_citations"]:
        issues.append(f"Cites sources that do not exist: {cit['invalid_citations']}")
    if not cit["citations"]:
        issues.append("The reasoning cites no source [S#].")
    unsupported = provision_signals(text, hits, json.dumps(allegation))
    if unsupported:
        issues.append(f"Names provisions not in the sources: {', '.join(unsupported)}")
    bad_nums = number_signals(text, allowed_numbers(context, json.dumps(allegation)))
    if bad_nums:
        issues.append(f"Uses amounts that are not in the notice/reconciliation: {', '.join(bad_nums[:6])}")
    return {"ok": not issues, "issues": issues, **cit}


REQUIRED_DRAFT_PARTS = [("DRAFT banner", r"draft"), ("Prayer", r"prayer"), ("Annexure", r"annexure"),
                        ("Signature block", r"authori[sz]ed signatory|signature")]


def draft_signals(draft: str, hits, context: str) -> dict:
    issues = []
    low = (draft or "").lower()
    for name, pat in REQUIRED_DRAFT_PARTS:
        if not re.search(pat, low):
            issues.append(f"Draft is missing: {name}.")
    unsupported = provision_signals(draft, hits, context)
    if unsupported:
        issues.append(f"Draft names provisions not in the sources: {', '.join(unsupported)}")
    bad = number_signals(draft, allowed_numbers(context))
    if bad:
        issues.append(f"Draft uses amounts not in the notice/reconciliation: {', '.join(bad[:6])}")
    return {"ok": not issues, "issues": issues}


# ---------------------------------------------------------------- LLM judge
RUBRIC = """Score each criterion from 1 to 5 using these anchors:
- groundedness: 5 = every legal statement is supported by a cited source; 3 = mostly supported,
  one unsupported statement; 1 = key statements have no support in SOURCES.
- citation_accuracy: 5 = each [S#] supports the sentence it is attached to; 3 = some citations
  point to loosely related sources; 1 = citations are wrong or missing.
- correctness: 5 = legally and arithmetically correct for the facts given; 3 = minor error that
  does not change the outcome; 1 = wrong conclusion, wrong time limit, or wrong amount.
- completeness: 5 = answers every part / covers every allegation fact; 3 = one part missing;
  1 = most of the question is not answered.
- clarity: 5 = a CA can act on it directly; 3 = usable after editing; 1 = confusing.
verdict = "pass" only if every score is 4 or more; otherwise "revise".
Be strict. Do not reward length. If SOURCES do not cover the question, the correct answer says
"Not found in knowledge base - CA to verify" and should be scored high on groundedness."""


def make_judge(llm):
    """The judge can be a different (bigger) model: set JUDGE_MODEL in .env (same provider)."""
    name = os.getenv("JUDGE_MODEL", "").strip()
    if not name:
        return llm
    from llm import make_llm
    try:
        return make_llm(llm.name, model=name)
    except Exception as e:
        print(f"[judge] could not load JUDGE_MODEL {name}: {e}; using the main model")
        return llm


def llm_judge(judge, task: str, output: str, sources: str, context: str = "",
              max_tokens: int = 700) -> dict:
    system = ("You are a strict reviewer of GST work done for an Indian Chartered Accountant firm. "
              "You check the work against the SOURCES only.\n" + RUBRIC)
    prompt = f"""TASK GIVEN TO THE ASSISTANT:
{task}

{('CONTEXT (notice / reconciliation):' + chr(10) + context[:3000]) if context else ''}

SOURCES:
{sources}

ASSISTANT OUTPUT TO REVIEW:
{output}

Return JSON:
{{"groundedness": 1-5, "citation_accuracy": 1-5, "correctness": 1-5, "completeness": 1-5,
  "clarity": 1-5, "issues": ["specific problem and how to fix it"], "verdict": "pass | revise"}}"""
    try:
        r = judge.complete_json(system, prompt, max_tokens=max_tokens)
    except Exception as e:
        return {"error": str(e)[:200], "verdict": "pass", "issues": []}
    keys = ["groundedness", "citation_accuracy", "correctness", "completeness", "clarity"]
    scores = []
    for k in keys:
        try:
            r[k] = max(1, min(5, int(float(r.get(k, 3)))))
        except (TypeError, ValueError):
            r[k] = 3
        scores.append(r[k])
    r["score"] = round(sum(scores) / len(scores), 2)
    if min(scores) < 4:
        r["verdict"] = "revise"
    r["issues"] = [str(i) for i in (r.get("issues") or [])][:8]
    return r
