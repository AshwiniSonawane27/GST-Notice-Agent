# Expected results - Sai Agro Industries (DRC-01A under Section 74A, FY 2024-25)

Fictional test case. Every provision below is in the knowledge base (ICAI Background Material).

## Files to upload in "Analyse a notice"
| File | Upload box |
|---|---|
| `notice_drc01a_sai_agro.pdf` (or `notice_drc01a_sai_agro_scan.jpg`) | Notice |
| `returns_summary.csv` | Period-wise GSTR-1 / 3B / 2B summary |
| `purchase_register.csv` | Purchase register |
| `gstr2b_invoices.csv` | GSTR-2B invoice list |

## What the app should extract
| Field | Expected |
|---|---|
| Notice type | DRC-01A (Part A, rule 142(1A)) |
| Section invoked | Section 74A |
| Reference / date | DRC01A/NSK-II/2026/1183 / 20-10-2026 |
| GSTIN / name | 27AAKCS7788M1Z4 / Sai Agro Industries Private Limited |
| Tax period | 01-04-2024 to 31-03-2025 |
| Reply / payment due | 19-11-2026 |
| Allegations | 4 (three tax items + interest) |
| Total tax | Rs. 3,16,250 (CGST 1,58,125 + SGST 1,58,125) |
| Reply form | Part B of FORM GST DRC-01A |

## Likely positions (for the CA to judge)
| # | Allegation | Tax | Law (in KB) | Likely position |
|---|---|---|---|---|
| A1 | ITC on 7-seater motor car used by directors | 2,24,000 | Sec 17(5)(a) (Vol I p.396-397) | **Accept**. Pay with interest via DRC-03. |
| A2 | Supplier (Om Traders) did not pay tax; registration cancelled | 54,000 | Sec 16(2)(c) (Vol I p.363) | **Contest or partial** - CA judgment call: ask for proof of payment to supplier, goods receipt, follow-up with supplier. |
| A3 | Rule 42 common credit not reversed | 38,250 | Sec 17(2) + Rule 42: D1 = (E/F) x C2 = (45,00,000 / 6,00,00,000) x 5,10,000 (Vol I p.401) | **Accept** if E and F are correct; re-check 7.5% of 5,10,000 = 38,250. |
| A4 | Interest | to be computed | Sec 50(3) (Vol I p.811) | **Accept** on the accepted amounts, from the date of utilisation. |

Approximate totals: accepted about Rs. 2,62,250, contested about Rs. 54,000.

## Points the analysis should mention
- Section 74A time limit: notice within 42 months from the due date of the annual return (Sec 74A(2), Vol II p.1364).
- Pay tax + interest before the show cause notice: no notice and no penalty for the tax paid (Sec 74A(8)(i)).
  Otherwise penalty 10% of tax or Rs. 10,000, whichever is higher (Sec 74A(5)(i)).
- DRC-01A is issued under Rule 142(1A); submissions go in Part B (Vol II p.1344).

## Run as an automatic test
```
python evals.py notice --spec evals/notice_sai_agro.json --tag sai_pdf
python evals.py notice --spec evals/notice_sai_agro.json --scan --tag sai_scan
```

## Questions to try in "Ask a question"
1. Can we claim ITC on a car used by our directors?
2. The supplier has not paid the tax to the government. Can the department deny our ITC?
3. How is common credit reversed when we also sell exempt goods?
4. If we pay the tax and interest now, will a penalty still be levied under Section 74A?
