# GST Notice Assistant (RAG agent)

A Python RAG agent with a Streamlit UI. It runs **completely free** on your own PC with
Ollama (a local AI model), or optionally with the paid Claude API for better drafting.
The agent that reads a GST notice (PDF, scan or photo),
retrieves the relevant law, reconciles the taxpayer's returns data and drafts a reply
for a Chartered Accountant to approve. It also answers free-form questions over the
GST law documents you index.

## What it does

1. **Reads the notice.** Classifies it (ASMT-10, DRC-01A, DRC-01, DRC-01B, DRC-01C)
   and extracts every allegation as a structured item: issue, sections cited, tax period,
   tax, interest and penalty. Scanned notices and photos work because the model reads
   page images (vision model) as well as any text layer.
2. **Retrieves the law.** Hybrid retrieval: the exact text of every cited section/rule
   (Acts and Rules are chunked section-by-section) plus semantic search. If several
   versions of a law are indexed, it picks the one dated closest after the tax period.
   It warns when a cited provision is missing or the indexed text predates the period.
3. **Reconciles the data.** Period-wise GSTR-1 vs 3B and 3B vs 2B differences, plus an
   invoice-by-invoice match of the purchase register against GSTR-2B (tolerant of
   invoice-number formats like `RST/0451` vs `RST-451`), cancelled suppliers and a
   Section 16(4) time-limit indicator.
4. **Decides a position** per allegation: accept (pay via DRC-03), partially contest or
   fully contest, with computed amounts, citations, evidence list and open questions.
5. **Drafts the reply** in the right format (ASMT-11, DRC-06, or Part B of DRC-01A/01B/01C)
   with a reconciliation annexure. Download as Word or Markdown.

Every draft is marked for CA review. The agent is told to cite only retrieved law, to say
"not found in knowledge base" rather than guess, and never to invent notification numbers.

## Setup

See **VSCODE_SETUP.md** for step-by-step instructions on Windows. In short:

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env             # macOS/Linux: cp; then add your ANTHROPIC_API_KEY
python build_kb.py
streamlit run app.py
```

The embedding model (`BAAI/bge-small-en-v1.5`, about 130 MB) downloads on first run and
then works offline. For scanned knowledge-base PDFs, install the Tesseract binary as well
(`sudo apt install tesseract-ocr`, or the Windows installer); notices don't need it.

## Using it

1. **Knowledge base tab.** Upload the CGST/IGST/SGST Acts and Rules. The app detects the
   law, type and "updated to" date (from the PDF text or a date in the file name such as
   `24092021-...pdf`). Correct them if needed, then add.
2. **Analyse a notice tab.** Upload the notice and, optionally, the three data files.
   Click "Analyse notice".
3. **Ask a question tab.** Chat about the law or the notice you just analysed.

### Ready-made test case

`sample_data/test_case_shubh/` has a complete fictional case: an ASMT-10 notice (PDF and
scanned photo), matching returns CSVs, a case file with invoices, charts and a diagram, and
`expected_results.md` with the correct answers to check the agent against.

### Data file formats (see `sample_data/`)

| File | Required columns | Optional columns |
|---|---|---|
| Returns summary | `period, gstr1_output_tax, gstr3b_output_tax, gstr2b_itc, gstr3b_itc` | |
| Purchase register | `supplier_gstin, invoice_no, igst, cgst, sgst` | `cess, invoice_date, itc_claimed_date, supplier_status` |
| GSTR-2B invoices | `supplier_gstin, invoice_no, igst, cgst, sgst` | `cess, invoice_date, gstr2b_period` |

Column names are case-insensitive; dates are DD-MM-YYYY.

## Knowledge base: ICAI Background Material on GST (14th edition, July 2026)

The knowledge base is built **only** from the two ICAI volumes in `law_library/`:

| File | Covers |
|---|---|
| `Volume_I.pdf` | CGST Act Sections 1-58 with their Rules (registration, supply, ITC, invoices, returns, payment, refunds) |
| `Volume_II.pdf` | IGST, UTGST and Compensation Acts, and CGST Sections 59-174 (assessment, audit, demands 73/74/74A, appeals, penalties) |

`ingest_bgm.py` reads the book's layout and creates three kinds of passages, each tagged with
its section/rule number and the **printed book page**:

* `act` - bare text of a section (as printed in the book)
* `rules` - bare text of a rule
* `commentary` - ICAI's Introduction, Analysis, Issues and Concerns and FAQs (MCQs are skipped)

Commands:

    python build_kb.py --rebuild          clear the old index and index the two volumes
    python check_chunks.py                check that the PDFs are split into chunks properly
    python check_chunks.py --section 16   show the chunks for Section 16 (--rule 142 for a rule)
    python check_chunks.py --csv          write every chunk to data/chunks_check.csv

The commentary is an explanation of the law, not the law: the agent marks it "COMMENTARY"
in sources and bases positions on the Act/Rules text.

## Connecting live data (MCP)

`reconcile.py` defines a `ReturnsDataSource` interface. `FileDataSource` reads CSV/Excel
today. Implement `MCPDataSource` (GSP/ASP API or a GST-portal MCP server) to return the
same columns, and swap it in where `app.py` builds `FileDataSource`. Nothing else changes.

## Free vs paid model

| | Ollama (default) | Claude API |
|---|---|---|
| Cost | Free | Paid credits |
| Privacy | Data stays on your PC | Sent to Anthropic's API |
| Speed | Minutes per notice on a CPU; faster with a GPU | Seconds to a minute |
| Quality | Good for extraction and Q&A; drafts need more CA editing | Stronger reasoning and drafting |

Switch with `LLM_PROVIDER` in `.env` or the radio button in the sidebar. The knowledge base
(embeddings and ChromaDB) is free and local either way.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `build_kb.py` | Builds the knowledge base from `law_library/manifest.csv` |
| `agent.py` | Notice pipeline, prompts, reply drafting, Q&A |
| `rag.py` | ChromaDB knowledge base, section lookup, version warnings |
| `ingest.py` | PDF text/OCR extraction, metadata detection, section-aware chunking |
| `ingest_bgm.py` | Chunking for the ICAI Background Material volumes |
| `check_chunks.py` | Checks how the knowledge-base PDFs are chunked (no AI model needed) |
| `reconcile.py` | Returns and invoice reconciliation, data-source interface |
| `llm.py` | Model providers: Ollama (free, local) and Anthropic (paid) |
| `export.py` | Markdown to Word conversion |

## Points for the CA to confirm

- The notice-to-reply-form mapping is in `REPLY_FORM` in `reply.py`.
- The Section 16(4) check in `reconcile.py` uses the post-Finance Act 2022 limit
  (30 November after the financial year) and ignores the Section 16(5)/(6) relief, so it
  is an indicator only.
- Interest under Section 50 is not computed deterministically; check any interest figure.
