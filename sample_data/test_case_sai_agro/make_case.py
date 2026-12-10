"""Builds the fictional Sai Agro test case: a DRC-01A intimation under Section 74A for
FY 2024-25, a phone-photo version of it, and matching return / purchase / GSTR-2B files.
Every provision it cites is in the knowledge base (ICAI Background Material, Vol I & II).
Run:  python make_case.py   (needs: pip install reportlab pymupdf pillow)"""
import csv
import io
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).parent
SS = getSampleStyleSheet()
P = ParagraphStyle("p", parent=SS["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("s", parent=P, fontSize=8, leading=10)
CENTER = ParagraphStyle("c", parent=P, alignment=1)
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=11.5, spaceBefore=6, spaceAfter=4)

TAXPAYER = {"gstin": "27AAKCS7788M1Z4", "name": "Sai Agro Industries Private Limited",
            "address": "Gat No. 412, MIDC Sinnar, Nashik, Maharashtra 422103"}
NOTICE = {"ref": "DRC01A/NSK-II/2026/1183", "date": "20-10-2026", "period": "April 2024 to March 2025 (FY 2024-25)",
          "reply_by": "19-11-2026",
          "officer": "Superintendent, Range-II, CGST Division Nashik (fictional)"}
CAR = ("27AABCP4402Q1Z8", "Prime Motors Private Limited", "PM/MC/2024/0912", "14-08-2024", 0, 112000, 112000)
OM = [("27AFAPO5521K1ZQ", "Om Traders", "OT/124", "05-07-2024", 0, 9000, 9000),
      ("27AFAPO5521K1ZQ", "Om Traders", "OT/131", "19-07-2024", 0, 10500, 10500),
      ("27AFAPO5521K1ZQ", "Om Traders", "OT/146", "06-08-2024", 0, 7500, 7500)]
REGULAR = [("27AAACR6011K1Z2", "Rajhans Fertilisers", "RF/2291", "09-04-2024", 0, 21000, 21000),
           ("27AAGFK3390B1Z5", "Krishna Packaging", "KP-778", "16-05-2024", 0, 6400, 6400),
           ("24AAACG8822L1ZT", "Gujarat Agro Machines", "GAM/24/310", "03-06-2024", 41400, 0, 0),
           ("27AADCS1209E1ZK", "Shivam Electricals", "SE/0451", "22-09-2024", 0, 3600, 3600),
           ("27AABFT7765P1Z9", "Tirupati Transport", "TT/1188", "11-11-2024", 0, 2250, 2250),
           ("27AAACR6011K1Z2", "Rajhans Fertilisers", "RF/2507", "07-01-2025", 0, 18900, 18900)]


def inr(x: float) -> str:
    s = f"{abs(x):.2f}"
    whole, dec = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        whole = head + "," + tail
    return ("-" if x < 0 else "") + whole + "." + dec


def table(rows, widths, header=True, right_from=None, font=8.5):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA5B1")), ("FONTSIZE", (0, 0), (-1, -1), font),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EAF3")),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    if right_from is not None:
        st.append(("ALIGN", (right_from, 1 if header else 0), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def watermark(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 46)
    canvas.setFillColor(colors.Color(0.85, 0.2, 0.2, alpha=0.10))
    canvas.translate(A4[0] / 2, A4[1] / 2)
    canvas.rotate(35)
    canvas.drawCentredString(0, 0, "SPECIMEN - FICTIONAL")
    canvas.restoreState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(15 * mm, 10 * mm, "Fictional test document for software testing. Not an official "
                      "government document. All names, GSTINs and amounts are invented.")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {doc.page}")


def notice_story():
    s = [Paragraph("<b>FORM GST DRC-01A</b> &nbsp;(SPECIMEN)", ParagraphStyle("t", parent=CENTER, fontSize=13)),
         Paragraph("[See rule 142 (1A)]", CENTER),
         Paragraph("<b>Part A</b> - Intimation of tax ascertained as being payable under section 74A", CENTER),
         Spacer(1, 8),
         table([["Reference No.", NOTICE["ref"], "Date", NOTICE["date"]],
                ["To (GSTIN)", TAXPAYER["gstin"], "Name", Paragraph(TAXPAYER["name"], P)],
                ["Address", Paragraph(TAXPAYER["address"], P), "Tax period", Paragraph(NOTICE["period"], P)]],
               [28 * mm, 58 * mm, 22 * mm, 72 * mm], header=False),
         Spacer(1, 8),
         Paragraph("Subject: Intimation of tax ascertained as payable for FY 2024-25 under section 74A of the "
                   "Central Goods and Services Tax Act, 2017 read with rule 142(1A) of the CGST Rules, 2017.", P),
         Spacer(1, 4),
         Paragraph("On verification of the returns furnished by you, the GSTR-2B statements and the information "
                   "available on the common portal, the tax mentioned below has been ascertained as payable by "
                   "you. The reasons are given in the table below and the computation in the Annexure. These "
                   "short payments do not appear to involve fraud, wilful misstatement or suppression of facts.", P),
         Spacer(1, 6)]
    rows = [["Sl.", "Grounds", "Section / Rule", "IGST", "CGST", "SGST", "Total"],
            ["1", Paragraph(f"Input tax credit availed in GSTR-3B for August 2024 on purchase of a passenger "
                            f"motor car (seating capacity 7 including driver), invoice {CAR[2]} dated {CAR[3]} of "
                            f"{CAR[1]} ({CAR[0]}). The car is used by the directors and not for further supply "
                            f"of motor vehicles or transportation of passengers.", SMALL),
             Paragraph("Section 17(5)(a)", SMALL), inr(0), inr(112000), inr(112000), inr(224000)],
            ["2", Paragraph("ITC availed on invoices OT/124, OT/131 and OT/146 (July-August 2024) of Om Traders "
                            "(27AFAPO5521K1ZQ). The supplier reported the invoices in GSTR-1 but did not file "
                            "GSTR-3B or pay the tax for those months; its registration was cancelled with effect "
                            "from 01-07-2024. Tax charged has not been paid to the Government.", SMALL),
             Paragraph("Section 16(2)(c)", SMALL), inr(0), inr(27000), inr(27000), inr(54000)],
            ["3", Paragraph("Common input tax credit attributable to exempt supplies (sale of unprocessed "
                            "agricultural produce) not reversed for FY 2024-25. Computation in Annexure, Part C.",
                            SMALL),
             Paragraph("Section 17(2) r/w Rule 42", SMALL), inr(0), inr(19125), inr(19125), inr(38250)],
            ["4", Paragraph("Interest on the above input tax credit wrongly availed and utilised, from the date "
                            "of utilisation until the date of payment.", SMALL),
             Paragraph("Section 50(3)", SMALL), "As applicable", "", "", "To be computed"],
            ["", Paragraph("<b>Total tax</b>", SMALL), "", inr(0), inr(158125), inr(158125), inr(316250)]]
    s.append(table(rows, [9 * mm, 72 * mm, 26 * mm, 16 * mm, 18 * mm, 18 * mm, 21 * mm], right_from=3, font=8))
    s += [Spacer(1, 8),
          Paragraph("You are hereby advised to pay the tax ascertained above along with interest payable under "
                    "section 50 through FORM GST DRC-03 and to inform the undersigned of the payment, on or before "
                    f"<b>{NOTICE['reply_by']}</b>. If the tax and interest are so paid before the notice under "
                    "section 74A(1) is served, no notice will be issued and no penalty will be payable in respect "
                    "of the tax so paid [section 74A(8)(i)].", P),
          Spacer(1, 4),
          Paragraph("If you wish to make partial payment or file submissions against the above ascertainment, "
                    f"you may do so in <b>Part B of FORM GST DRC-01A</b> on or before {NOTICE['reply_by']}. "
                    "Failing payment or satisfactory submissions, a show cause notice will be issued under "
                    "section 74A(1), and penalty under section 74A(5)(i) - ten per cent of the tax or "
                    "Rs. 10,000, whichever is higher - may be imposed in addition to tax and interest.", P),
          Spacer(1, 16),
          Paragraph(f"Signature: ____________<br/>Name: R. S. Deshmukh (fictional)<br/>{NOTICE['officer']}", P),
          PageBreak(),
          Paragraph("<b>Annexure to DRC-01A No. " + NOTICE["ref"] + "</b>", ParagraphStyle("a", parent=CENTER,
                                                                                         fontSize=11)),
          Paragraph("Part A - Ground 1: motor car (Section 17(5)(a))", H2),
          table([["Supplier GSTIN", "Supplier", "Invoice", "Date", "CGST", "SGST", "Total ITC"],
                 [CAR[0], CAR[1], CAR[2], CAR[3], inr(CAR[5]), inr(CAR[6]), inr(CAR[5] + CAR[6])]],
                [30 * mm, 42 * mm, 30 * mm, 20 * mm, 18 * mm, 18 * mm, 22 * mm], right_from=4, font=8),
          Paragraph("Taxable value Rs. 8,00,000 at 28% (CGST 14% + SGST 14%). ITC availed in GSTR-3B for August 2024.",
                    SMALL),
          Paragraph("Part B - Ground 2: supplier did not pay tax (Section 16(2)(c))", H2),
          table([["Supplier GSTIN", "Supplier", "Invoice", "Date", "CGST", "SGST", "Total ITC"]] +
                [[r[0], r[1], r[2], r[3], inr(r[5]), inr(r[6]), inr(r[5] + r[6])] for r in OM] +
                [["", "", "", "Total", inr(27000), inr(27000), inr(54000)]],
                [30 * mm, 42 * mm, 30 * mm, 20 * mm, 18 * mm, 18 * mm, 22 * mm], right_from=4, font=8),
          Paragraph("Supplier status on the portal: registration cancelled w.e.f. 01-07-2024; GSTR-3B not filed "
                    "for July 2024 onwards.", SMALL),
          Paragraph("Part C - Ground 3: reversal of common credit (Rule 42)", H2),
          table([["Item", "Description", "Amount (Rs.)"],
                 ["C2", "Common input tax credit for FY 2024-25", inr(510000)],
                 ["E", "Value of exempt supplies (unprocessed agricultural produce)", inr(4500000)],
                 ["F", "Total turnover of the registered person", inr(60000000)],
                 ["D1 = (E / F) x C2", "Common credit attributable to exempt supplies = 7.5% x 5,10,000",
                  inr(38250)],
                 ["", "Reversed in GSTR-3B during the year", inr(0)],
                 ["", "Short reversal (CGST 19,125 + SGST 19,125)", inr(38250)]],
                [36 * mm, 110 * mm, 34 * mm], right_from=2, font=8)]
    return s


def build_pdf():
    doc = SimpleDocTemplate(str(HERE / "notice_drc01a_sai_agro.pdf"), pagesize=A4, leftMargin=15 * mm,
                            rightMargin=15 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                            title="Specimen DRC-01A - fictional")
    doc.build(notice_story(), onFirstPage=watermark, onLaterPages=watermark)


def build_scan():
    """First page as a slightly rotated, blurred phone photo (tests OCR / image reading)."""
    import pymupdf
    from PIL import Image, ImageEnhance, ImageFilter
    page = pymupdf.open(HERE / "notice_drc01a_sai_agro.pdf")[0]
    img = Image.open(io.BytesIO(page.get_pixmap(dpi=130).tobytes("png"))).convert("L")
    img = img.rotate(-1.1, expand=True, fillcolor=235).filter(ImageFilter.GaussianBlur(0.6))
    ImageEnhance.Brightness(img).enhance(0.93).save(HERE / "notice_drc01a_sai_agro_scan.jpg", quality=72)


def write_csvs():
    months = [f"2024-{m:02d}" for m in range(4, 13)] + [f"2025-{m:02d}" for m in range(1, 4)]
    out = [412000, 398500, 405200, 431800, 446300, 418900, 452700, 439100, 401600, 388400, 395200, 462300]
    itc = [168200, 161400, 170900, 182300, 401500, 171800, 183600, 176200, 162900, 158700, 160400, 189100]
    with open(HERE / "returns_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["period", "gstr1_output_tax", "gstr3b_output_tax", "gstr2b_itc", "gstr3b_itc"])
        for m, o, i in zip(months, out, itc):
            w.writerow([m, o, o, i, i])  # returns match: the issues are eligibility, not mismatches
    status = {r[0]: "Active" for r in REGULAR + [CAR]}
    status[OM[0][0]] = "Cancelled"
    claimed = {"OT/124": "20-08-2024", "OT/131": "20-08-2024", "OT/146": "20-09-2024", CAR[2]: "20-09-2024"}
    with open(HERE / "purchase_register.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["supplier_gstin", "supplier_name", "invoice_no", "invoice_date", "igst", "cgst", "sgst",
                    "itc_claimed_date", "supplier_status"])
        for r in REGULAR + [CAR] + OM:
            w.writerow(list(r) + [claimed.get(r[2], ""), status[r[0]]])
    with open(HERE / "gstr2b_invoices.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["supplier_gstin", "invoice_no", "invoice_date", "igst", "cgst", "sgst", "gstr2b_period"])
        for r in REGULAR + [CAR] + OM:  # all appear in 2B (Om Traders filed GSTR-1 but paid no tax)
            d = r[3].split("-")
            w.writerow([r[0], r[2], r[3], r[4], r[5], r[6], f"{d[2]}-{d[1]}"])


if __name__ == "__main__":
    write_csvs()
    build_pdf()
    build_scan()
    print("Created notice_drc01a_sai_agro.pdf, notice_drc01a_sai_agro_scan.jpg, returns_summary.csv, "
          "purchase_register.csv, gstr2b_invoices.csv")
