"""Streamlit UI for the GST notice agent.  Run:  streamlit run app.py"""
from datetime import date

import pandas as pd
import streamlit as st

from agent import CATEGORIES, REPLY_FORM, NoticeAgent
from config import settings
from export import markdown_to_docx
from notice_checks import inr
from ingest import DOC_KINDS, build_chunks, inspect_pdf
from llm import make_llm
from rag import KnowledgeBase
from reconcile import FileDataSource, build_reconciliation, load_table

st.set_page_config(page_title="GST Notice Assistant", page_icon="📑", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1200px;}
  h1 {font-weight: 700; letter-spacing: -0.01em;}
  .note {background:#FFF6E0; border-left:4px solid #C98A00; padding:.7rem 1rem;
         border-radius:4px; margin:.4rem 0; font-size:.93rem;}
  .pos-accept {color:#1E6B3A; font-weight:600;}
  .pos-partial {color:#9A6400; font-weight:600;}
  .pos-contest {color:#A12A2A; font-weight:600;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the knowledge base")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()


@st.cache_resource(show_spinner=False)
def get_llm(provider: str, model: str, key: str):
    return make_llm(provider, model=model, api_key=key)


@st.cache_data(show_spinner=False)
def cached_inspect(data: bytes, name: str) -> dict:
    return inspect_pdf(data, name)


def money(x) -> str:
    try:
        return "₹" + inr(float(x))  # Indian format: ₹3,16,250.00
    except (TypeError, ValueError):
        return "—"


kb = get_kb()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    providers = ["ollama", "openai", "anthropic"]
    provider = st.radio("AI model", providers, index=providers.index(settings.provider)
                        if settings.provider in providers else 0,
                        format_func=lambda p: {"ollama": "Ollama (free, on this PC)",
                                               "openai": "vLLM / OpenAI-compatible server",
                                               "anthropic": "Claude API (paid)"}[p])
    if provider == "ollama":
        model = st.text_input("Ollama model", value=settings.ollama_model)
        api_key = ""
        st.caption("Free and private. Slower than the API, and drafts need more review.")
    elif provider == "openai":
        model = st.text_input("Model", value=settings.openai_model)
        api_key = st.text_input("API key (if the server needs one)", value=settings.openai_api_key,
                                type="password") or "not-needed"
        st.caption(f"Server: {settings.openai_base_url} (OPENAI_BASE_URL in .env)")
    else:
        api_key = st.text_input("Anthropic API key", value=settings.anthropic_api_key, type="password")
        model = st.text_input("Claude model", value=settings.model)
    docs = kb.documents()
    st.divider()
    st.subheader("Knowledge base")
    st.write(f"{len(docs)} documents, {sum(d['chunks'] for d in docs)} passages")
    newest = kb.newest_as_on()
    if newest:
        age = (date.today() - newest).days
        st.write(f"Newest law text: {newest:%d %b %Y}")
        if age > settings.stale_after_days:
            st.markdown(f"<div class='note'>Your newest law text is {age} days old. "
                        "Add the latest amended Acts and Rules before relying on answers.</div>",
                        unsafe_allow_html=True)
    else:
        st.write("No law documents yet.")

agent = None
if provider == "ollama" or api_key:
    try:
        agent = NoticeAgent(get_llm(provider, model, api_key), kb)
    except Exception as e:
        st.sidebar.error(str(e))
        if st.sidebar.button("Retry connection"):
            get_llm.clear()
            st.rerun()

st.title("GST Notice Assistant")
st.caption("Reads a GST notice, finds the law, reconciles your returns and drafts a reply for CA approval.")

tab_kb, tab_notice, tab_ask = st.tabs(["Knowledge base", "Analyse a notice", "Ask a question"])

# ------------------------------------------------------------------ knowledge base
with tab_kb:
    st.subheader("Add law documents")
    st.write("Upload official GST Acts, Rules, amending Acts (Finance Acts), notifications or "
             "circulars as PDF. For a large library, use law_library/ and build_kb.py instead.")
    st.caption("Date: for Acts and Rules, the date the text is updated to; for amending Acts, the "
               "date of enactment; for notifications and circulars, the date of issue.")
    files = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True, key="kb_files")
    if files:
        with st.container(border=True):
            plans = []
            for f in files:
                data = f.getvalue()
                info = cached_inspect(data, f.name)
                st.markdown(f"**{f.name}** · {info['pages']} pages"
                            + (f" · {info['scanned_pages']} scanned pages (OCR)" if info["scanned_pages"] else ""))
                c1, c2, c3, c4 = st.columns(4)
                publisher = c4.selectbox("Official source", ["India Code", "CBIC", "e-Gazette",
                                         "ICAI", "GST Council", "State GST dept", "Other"], key=f"p_{f.name}")
                kind = c1.selectbox("Type", DOC_KINDS, index=DOC_KINDS.index(info["kind"]), key=f"k_{f.name}")
                law = c2.text_input("Law", value=info["law"], key=f"l_{f.name}")
                known = c3.checkbox("Date known", value=info["as_on"] is not None, key=f"c_{f.name}")
                as_on = c3.date_input("Date", value=info["as_on"] or date.today(),
                                      key=f"d_{f.name}", disabled=not known, format="DD/MM/YYYY")
                plans.append((f.name, data, kind, law, as_on if known else None, publisher))
            if st.button("Add to knowledge base", type="primary"):
                for name, data, kind, law, as_on, publisher in plans:
                    with st.spinner(f"Indexing {name}"):
                        doc_id, chunks = build_chunks(data, name, kind, law, as_on, publisher)
                        n = kb.add(doc_id, chunks)
                    st.success(f"Added {name}: {n} passages")
                st.rerun()

    st.subheader("Indexed documents")
    if docs:
        df = pd.DataFrame(docs)[["source", "law", "kind", "as_on", "publisher", "chunks", "doc_id"]]
        df.columns = ["File", "Law", "Type", "Date", "Source", "Passages", "ID"]
        st.dataframe(df, hide_index=True, width="stretch")
        remove = st.selectbox("Remove a document", [""] + [d["source"] for d in docs])
        if remove and st.button(f"Remove {remove}"):
            kb.delete(next(d["doc_id"] for d in docs if d["source"] == remove))
            st.rerun()
    else:
        st.info("The knowledge base is empty. Add the CGST Act and CGST Rules to begin.")

# ------------------------------------------------------------------ notice
with tab_notice:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Upload the notice")
        notice_file = st.file_uploader("Notice (PDF, scan or photo)", type=["pdf", "png", "jpg", "jpeg"])
    with right:
        st.subheader("Returns data (optional)")
        st.write("Improves accuracy. Formats are in sample_data/.")
        f_sum = st.file_uploader("Period-wise GSTR-1 / 3B / 2B summary", type=["csv", "xlsx"])
        f_pur = st.file_uploader("Purchase register", type=["csv", "xlsx"])
        f_2b = st.file_uploader("GSTR-2B invoice list", type=["csv", "xlsx"])

    run = st.button("Analyse notice", type="primary", disabled=not (notice_file and agent))
    if not agent:
        st.caption("Start Ollama (free) or add an Anthropic API key in the sidebar to analyse notices.")
    elif not docs:
        st.markdown("<div class='note'>The knowledge base is empty, so replies will have no legal "
                    "citations. Add the Acts and Rules first.</div>", unsafe_allow_html=True)

    if run:
        try:
            source = FileDataSource(
                load_table(f_sum.getvalue(), f_sum.name) if f_sum else None,
                load_table(f_pur.getvalue(), f_pur.name) if f_pur else None,
                load_table(f_2b.getvalue(), f_2b.name) if f_2b else None)
            recon = build_reconciliation(source)
        except Exception as e:
            st.error(f"Could not read the returns data: {e}. Check the column names against sample_data/.")
            recon = {}
        with st.status("Analysing the notice", expanded=True) as status:
            try:
                st.session_state.analysis = agent.analyse(
                    notice_file.getvalue(), notice_file.type, recon, progress=st.write)
                status.update(label="Analysis complete", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Analysis failed", state="error")
                st.error(f"{type(e).__name__}: {e}")

    a = st.session_state.get("analysis")
    if a:
        n = a["notice"]
        st.divider()
        st.subheader(f"{n.get('notice_type', 'Notice')} · {n.get('reference_no') or 'no reference'}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total demand", money(n.get("total_demand")))
        m2.metric("Allegations", len(n.get("allegations", [])))
        m3.metric("Reply due", n.get("reply_due_date") or "Not stated")
        m4.metric("Reply in", REPLY_FORM.get(n.get("notice_type"), "Check notice"))
        st.write(f"GSTIN {n.get('gstin') or '—'} · {n.get('taxpayer_name') or ''} · "
                 f"Period {n.get('tax_period_from') or '?'} to {n.get('tax_period_to') or '?'} · "
                 f"{n.get('section_invoked') or ''}")
        if n.get("extraction_warnings"):
            st.error("The amounts read from the notice do not add up. Compare these with the notice "
                     "before using the reply:\n\n" + "\n".join(f"- {w}" for w in n["extraction_warnings"]))
        if n.get("extraction_notes"):
            st.info("Corrected automatically from the notice's text:\n\n" +
                    "\n".join(f"- {w}" for w in n["extraction_notes"]))
        from reply import totals as _totals
        t = _totals(a["results"])
        if a["results"]:
            st.write(f"Tax alleged {money(t['alleged'])} · accepted {money(t['accepted'])} · "
                     f"contested {money(t['contested'])}")
        if n.get("notes"):
            st.markdown(f"<div class='note'>{n['notes']}</div>", unsafe_allow_html=True)

        st.subheader("Allegations and positions")
        for r in a["results"]:
            al, pos = r.allegation, r.position
            p = pos.get("position", "?")
            with st.expander(f"{al.get('id')} · {CATEGORIES.get(al.get('category'), al.get('category'))} · "
                             f"tax {money(al.get('tax_amount'))} · {p.upper()}"):
                st.write(al.get("issue"))
                st.write(f"Cited: {al.get('sections_cited') or '—'} · Period: {al.get('tax_period') or '—'}")
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"Position: <span class='pos-{p}'>{p}</span>", unsafe_allow_html=True)
                c2.write(f"Tax accepted: {money(pos.get('tax_accepted'))}")
                c3.write(f"Tax contested: {money(pos.get('tax_contested'))}")
                st.markdown("**Reasoning**")
                st.write(pos.get("reasoning", ""))
                if pos.get("computation"):
                    st.markdown("**Computation**")
                    st.write(pos["computation"])
                if pos.get("evidence"):
                    st.markdown("**Evidence to attach**")
                    st.write("\n".join(f"- {e}" for e in pos["evidence"]))
                if pos.get("open_questions"):
                    st.markdown("**For the CA to confirm**")
                    st.write("\n".join(f"- {q}" for q in pos["open_questions"]))
                q = getattr(r, "quality", {}) or {}
                judged = q.get("judge") or {}
                st.caption(f"Confidence: {pos.get('confidence', '—')} · Checks: "
                           f"{'passed' if (q.get('signals') or {}).get('ok') else 'see notes below'}"
                           + (f" · judge {judged['score']}/5" if judged.get("score") else "")
                           + (f" · revised {q['revisions']}x" if q.get("revisions") else ""))
                if agent and st.button("Save as CA-approved position", key=f"approve_{al.get('id')}",
                             help="Stores this allegation and position as a past case. Similar "
                                  "allegations will be decided consistently with it."):
                    agent.memory.save_case(n, al, pos)
                    st.success("Saved to memory.")
                for w in r.warnings:
                    st.markdown(f"<div class='note'>{w}</div>", unsafe_allow_html=True)
                if r.hits:
                    st.markdown("**Law used**")
                    for i, h in enumerate(r.hits, 1):
                        st.caption(f"[S{i}] {h.label}")

        if a["recon"]:
            st.subheader("Reconciliation")
            if "summary" in a["recon"]:
                st.dataframe(a["recon"]["summary"], hide_index=True, width="stretch")
            inv = a["recon"].get("invoices")
            if inv:
                st.write(f"Books: {inv['books_invoices']} invoices, ITC {money(inv['itc_books'])} · "
                         f"GSTR-2B: {inv['gstr2b_invoices']} invoices, ITC {money(inv['itc_2b'])} · "
                         f"Matched: {inv['matched']}")
                for key, label in [("in_books_not_in_2b", "In books, not in GSTR-2B"),
                                   ("value_mismatch", "Tax amount differs"),
                                   ("in_2b_not_in_books", "In GSTR-2B, not in books"),
                                   ("flags", "Other flags")]:
                    if inv[key]:
                        st.markdown(f"**{label}**")
                        st.dataframe(pd.DataFrame(inv[key]), hide_index=True, width="stretch")

        if a.get("trace_id"):
            st.caption(f"Trace id {a['trace_id']} · details: python evals.py report")
        st.subheader("Draft reply")
        st.markdown(a["draft"])
        d1, d2 = st.columns(2)
        d1.download_button("Download Word file", markdown_to_docx(a["draft"]),
                           file_name=f"reply_{n.get('notice_type', 'notice')}.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        d2.download_button("Download Markdown", a["draft"], file_name="reply.md")

# ------------------------------------------------------------------ Q&A
with tab_ask:
    st.subheader("Ask about GST law or your notice")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    question = st.chat_input("e.g. What is the time limit to claim ITC under Section 16(4)?",
                             disabled=agent is None)
    if question and agent:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the law"):
                notice = (st.session_state.get("analysis") or {}).get("notice")
                reply, hits = agent.answer(question, st.session_state.chat, notice)
            st.markdown(reply)
            if getattr(agent, "last_quality", ""):
                st.caption(agent.last_quality)
            with st.expander("Sources"):
                for i, h in enumerate(hits, 1):
                    st.caption(f"[S{i}] {h.label}")
        st.session_state.chat += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": reply}]
    if st.session_state.chat:
        c1, c2 = st.columns(2)
        if agent and c1.button("Save last answer as CA-approved",
                     help="Used as a worked example for similar questions in future."):
            last_q = next(m["content"] for m in reversed(st.session_state.chat) if m["role"] == "user")
            last_a = next(m["content"] for m in reversed(st.session_state.chat) if m["role"] == "assistant")
            agent.memory.save_qa(last_q, last_a)
            st.success("Saved to memory.")
        if c2.button("Clear conversation"):
            st.session_state.chat = []
            st.rerun()
