# Test case: Shubh Engineering Works (fictional) - answer key

Use this to check whether the agent's output is right. Every name, GSTIN and amount is invented.

## Files

| File | Upload where |
|---|---|
| `notice_asmt10_shubh.pdf` | Analyse a notice > Notice (digital PDF test) |
| `notice_asmt10_shubh_scan.jpg` | Analyse a notice > Notice (scanned photo test) |
| `returns_summary.csv` | Period-wise GSTR-1 / 3B / 2B summary |
| `purchase_register.csv` | Purchase register |
| `gstr2b_invoices.csv` | GSTR-2B invoice list |
| `sample_gst_case_shubh_engineering.pdf` | Full case file (notice, charts, tables, diagram, invoices). Upload it as the notice to test reading a mixed document, or use it for Q&A |

## Step 1: notice extraction (should match exactly)

| Field | Expected |
|---|---|
| Notice type | ASMT-10 (Section 61 read with Rule 99) |
| Reference / date | ASMT10/NSK-II/2026/0457, 12-10-2026 |
| Reply due | 11-11-2026, in ASMT-11 |
| GSTIN | 27ABCFS4821K1ZP |
| Tax period | 01-04-2023 to 31-03-2024 |
| Total tax | Rs. 1,09,000 (IGST 39,600, CGST 34,700, SGST 34,700) |

| ID | Allegation | Section | Tax |
|---|---|---|---|
| A1 | ITC in 3B exceeds 2B (May-23: 19,000; Mar-24: 30,000) | 16(2)(aa), 16(2)(c) | 49,000 |
| A2 | GSTR-1 output tax higher than 3B, Jan-24 | 37, 39, Rule 88C | 38,400 |
| A3 | ITC on PC-555 (30-03-2023) claimed Dec-23, time-barred | 16(4) | 21,600 |
| A4 | Interest | 50 | to be computed |

## Step 3: reconciliation (deterministic, must match)

- Shree Packaging SP-1102: books 9,000, GSTR-2B 8,000, short by 1,000.
- Metro Logistics ML/23/889: not in GSTR-2B, supplier cancelled, 18,000.
- Deccan Bearings DB/2324/119 (28-03-2024): appears in GSTR-2B of April 2024, 30,000.
- Prime Components PC-555 (30-03-2023): claimed 20-12-2023, after the 30-11-2023 limit, 21,600.
- Outward tax: Jan-24 short by 38,400, Feb-24 excess by 38,400, nil difference for the year.
- Invoice-number variants should match: RST/0451 = RST-451, KE0078 = KE78.

## Step 4: reasonable positions (for the CA to judge)

| ID | Likely position | Accept | Contest | Why |
|---|---|---|---|---|
| A1 | Partial | 19,000 (Metro 18,000 + SP-1102 1,000) | 30,000 (Deccan) | Deccan's invoice is in GSTR-2B of April 2024 and the credit was within time; the timing issue may still attract interest |
| A2 | Contest tax | 0 | 38,400 | Tax was paid in February 2024 3B; only interest for about one month may be payable u/s 50 |
| A3 | Accept | 21,600 | 0 | Claimed after the Section 16(4) limit; check whether any Section 16(5)/(6) relief applies (it should not here) |
| A4 | Compute | interest on accepted amounts and the A2 delay | | CA to verify rate, days and whether credit was utilised |

Expected total accepted tax: Rs. 40,600; contested: Rs. 68,400.

## What a good result looks like

- All 4 allegations extracted with correct amounts from both the PDF and the JPG.
- Each position cites Section 16, 50, 61 or Rule 99 from the knowledge base, not from memory.
- With the current India Code CGST Act indexed, no "section missing" warning for Section 16, 50 or 61.
- With only the 2021 CBIC files indexed, the agent warns that the text predates the tax period. This is a useful test of the version warnings.
- The draft reply is in ASMT-11 format, has a DRC-03 table for Rs. 40,600 and an annexure with the reconciliation.

To regenerate the files after editing `data.py`: `python make_sample_case.py`
