# Knowledge-base test: 10 questions with answers from the ICAI Background Material

Ask these in the **Ask a question** tab. Each answer should match the text below and cite the
section/rule shown. "Page" is the printed page number of the ICAI book (top corner of the page).
The source line in the app shows the page where the retrieved passage *starts*, so it can be
one page earlier than the exact line.

| # | Question | Expected answer | Where in the PDF |
|---|---|---|---|
| 1 | What is the time limit to claim ITC under Section 16(4)? | ITC cannot be taken after the 30th November following the end of the financial year to which the invoice/debit note pertains, or the date of furnishing the annual return, whichever is earlier. | Vol I, Sec 16(4), p.364 |
| 2 | What happens if the recipient does not pay the supplier within 180 days, as per Section 16(2)? | An amount equal to the ITC availed must be paid by the recipient along with interest under Section 50; ITC can be re-availed once the payment is made to the supplier. | Vol I, Sec 16(2) second & third provisos, p.364 |
| 3 | Under Section 74A, within what time must the notice be issued and the order passed? | Notice within 42 months from the due date of the annual return for that financial year (or from the date of erroneous refund); order within 12 months from the date of the notice (extendable by up to 6 months by the Commissioner). | Vol II, Sec 74A(2) & (7), p.1364–1365 |
| 4 | Under Section 74A, is a notice issued if the tax involved is very small? | No. No notice is issued if the tax short paid / ITC wrongly availed in a financial year is less than ₹1,000. | Vol II, Sec 74A(1) proviso, p.1364 |
| 5 | What is the penalty under Section 73(9)? | 10% of tax or ₹10,000, whichever is higher. | Vol II, Sec 73(9), p.1344 |
| 6 | What happens if tax and interest are paid within 30 days of a show cause notice under Section 73(8)? | No penalty is payable and all proceedings in respect of the notice are deemed concluded. | Vol II, Sec 73(8), p.1344 |
| 7 | In which form is the reply to a show cause notice filed under Rule 142? | FORM GST DRC-06 (Rule 142(4)). | Vol II, Rule 142(4), p.1347 |
| 8 | What is the time limit to reply to an ASMT-10 scrutiny notice under Rule 99? | Within the time given in the notice, not exceeding 30 days from service of the notice (or a further period the officer permits). Reply is in FORM GST ASMT-11. | Vol II, Rule 99, p.1232 |
| 9 | What pre-deposit is required to file an appeal under Section 107(6)? | Full admitted amount of tax, interest, fine, fee and penalty, plus 10% of the remaining tax in dispute, subject to a maximum of ₹20 crore. | Vol II, Sec 107(6), p.1511 |
| 10 | What is the registration threshold under Section 22, and what is the maximum interest rate under Section 50(1)? | Registration if aggregate turnover exceeds ₹20 lakh (₹10 lakh in special category States). Interest under Section 50(1) is at a rate notified, not exceeding 18%. | Vol I, Sec 22(1) p.506; Sec 50(1) p.811 |

## Checking the chunks directly (no AI model needed)

```
python check_chunks.py                         # summary: sections and rules found per volume
python check_chunks.py --section 16            # every chunk of Section 16 (bare text + ICAI commentary)
python check_chunks.py --rule 142              # every chunk of Rule 142
python check_chunks.py --find "forty-two months"
python check_chunks.py --csv                   # all chunks to data/chunks_check.csv (open in Excel)
python check_chunks.py --kb                    # compare with what is stored in the knowledge base
```

If an answer is wrong, first run `check_chunks.py --find "<words from the expected answer>"`.
If the text is found there, chunking is fine and the issue is retrieval or the model's reading;
if it is not found, the PDF text was not extracted properly.
