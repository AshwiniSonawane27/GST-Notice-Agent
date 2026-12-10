"""Generate the fictional test case: CSVs, a full case-file PDF, a notice-only PDF and a
'scanned' notice photo.  Run:  python make_sample_case.py"""
import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle, KeepTogether)

from data import GSTR2B, ITC, ITC_3B, MONTHS, NOTICE, OUT, OUT_3B, PURCHASES, TAXPAYER

HERE = Path(__file__).parent
SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], fontSize=16, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("p", parent=SS["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("s", parent=P, fontSize=8, leading=10, textColor=colors.HexColor("#444444"))
CENTER = ParagraphStyle("c", parent=P, alignment=1)
INK = colors.HexColor("#1D4E89")


def inr(x: float) -> str:
    s = f"{abs(x):.2f}"; whole, dec = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1])
        whole = head + "," + tail
    return ("-" if x < 0 else "") + whole + "." + dec


def table(rows, widths, header=True, align_right_from=None, font=8.5):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA5B1")),
          ("FONTSIZE", (0, 0), (-1, -1), font), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E3EAF3")),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    if align_right_from is not None:
        st.append(("ALIGN", (align_right_from, 1 if header else 0), (-1, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def watermark(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 46); canvas.setFillColor(colors.Color(0.85, 0.2, 0.2, alpha=0.10))
    canvas.translate(A4[0] / 2, A4[1] / 2); canvas.rotate(35)
    canvas.drawCentredString(0, 0, "SPECIMEN - FICTIONAL")
    canvas.restoreState()
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(colors.grey)
    canvas.drawString(15 * mm, 10 * mm, "Fictional test document for software testing. Not an official "
                      "government document. All names, GSTINs and amounts are invented.")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"Page {doc.page}")


# ------------------------------------------------------------------ CSVs
def write_csvs():
    with open(HERE / "returns_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["period", "gstr1_output_tax", "gstr3b_output_tax", "gstr2b_itc", "gstr3b_itc"])
        for row in zip(MONTHS, OUT, OUT_3B, ITC, ITC_3B):
            w.writerow(row)
    with open(HERE / "purchase_register.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["supplier_gstin", "supplier_name", "invoice_no", "invoice_date", "igst",
                                       "cgst", "sgst", "itc_claimed_date", "supplier_status"])
        w.writerows(PURCHASES)
    with open(HERE / "gstr2b_invoices.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["supplier_gstin", "invoice_no", "invoice_date", "igst", "cgst", "sgst", "gstr2b_period"])
        w.writerows(GSTR2B)


# ------------------------------------------------------------------ charts
def chart(kind: str) -> Image:
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=160)
    x = range(len(MONTHS)); labels = [m[2:] for m in MONTHS]
    if kind == "itc":
        a, b, la, lb, title = ITC_3B, ITC, "ITC claimed in GSTR-3B", "ITC available in GSTR-2B", "Monthly ITC: GSTR-3B vs GSTR-2B (Rs.)"
    else:
        a, b, la, lb, title = OUT, OUT_3B, "Tax as per GSTR-1", "Tax paid in GSTR-3B", "Monthly outward tax: GSTR-1 vs GSTR-3B (Rs.)"
    ax.bar([i - 0.2 for i in x], a, 0.4, label=la, color="#1D4E89")
    ax.bar([i + 0.2 for i in x], b, 0.4, label=lb, color="#8FB3DA")
    for i, (p, q) in enumerate(zip(a, b)):
        if p != q:
            ax.annotate(f"{p - q:+,}", (i, max(p, q)), ha="center", va="bottom", fontsize=7, color="#A12A2A",
                        xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7); ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0, max(a + b) * 1.15); ax.set_title(title, fontsize=9); ax.legend(fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return Image(buf, width=180 * mm, height=72 * mm)


def flow_diagram() -> Image:
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=160); ax.axis("off")
    books = sum(p[4] + p[5] + p[6] for p in PURCHASES)
    boxes = [(f"Purchase register\n({len(PURCHASES)} invoices, Rs.{inr(books)[:-3]})", 0.08, 0.72), ("GSTR-2B\n(5 invoices)", 0.08, 0.22),
             ("Invoice-wise\nmatching", 0.42, 0.47),
             ("Matched: 3 invoices", 0.80, 0.88), ("Short in 2B: SP-1102 (Rs.1,000)", 0.80, 0.66),
             ("Not in 2B: Metro (cancelled),\nPrime (FY 22-23)", 0.80, 0.42), ("In April-24 2B: Deccan\n(Rs.30,000)", 0.80, 0.16)]
    for text, x, y in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=7.5, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.45", fc="#EEF3F9", ec="#1D4E89", lw=0.8))
    arrow = dict(arrowstyle="->", color="#1D4E89", lw=0.9)
    for y in (0.72, 0.22):
        ax.annotate("", xy=(0.34, 0.47), xytext=(0.19, y), xycoords="axes fraction", arrowprops=arrow)
    for y in (0.88, 0.66, 0.42, 0.16):
        ax.annotate("", xy=(0.62, y), xytext=(0.50, 0.47), xycoords="axes fraction", arrowprops=arrow)
    ax.set_title("Reconciliation flow: purchase register vs GSTR-2B (invoices under review)", fontsize=9)
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return Image(buf, width=180 * mm, height=65 * mm)


# ------------------------------------------------------------------ notice
def notice_story():
    s = []
    s.append(Paragraph("<b>FORM GST ASMT-10</b> &nbsp;(SPECIMEN)", ParagraphStyle("t", parent=CENTER, fontSize=13)))
    s.append(Paragraph("[See rule 99]", CENTER))
    s.append(Paragraph("Notice for intimating discrepancies in the return after scrutiny", CENTER))
    s.append(Spacer(1, 8))
    s.append(table([
        ["Reference No.", NOTICE["ref"], "Date", NOTICE["date"]],
        ["To (GSTIN)", TAXPAYER["gstin"], "Name", TAXPAYER["name"]],
        ["Address", Paragraph(TAXPAYER["address"], P), "Tax period", NOTICE["period"]],
    ], [28 * mm, 62 * mm, 22 * mm, 68 * mm], header=False))
    s.append(Spacer(1, 8))
    s.append(Paragraph(
        "Subject: Notice for intimating discrepancies in the returns for FY 2023-24 under section 61 of the "
        "Central Goods and Services Tax Act, 2017 read with rule 99 of the CGST Rules, 2017.", P))
    s.append(Spacer(1, 4))
    s.append(Paragraph(
        "The returns furnished by you for the above tax period have been scrutinised and the following "
        "discrepancies have been noticed. You are directed to explain the discrepancies within thirty days "
        f"of this notice, i.e. on or before <b>{NOTICE['reply_by']}</b>, in FORM GST ASMT-11. Tax, interest "
        "and any other amount payable may be paid through FORM GST DRC-03.", P))
    s.append(Spacer(1, 6))
    rows = [["Sl.", "Description of discrepancy", "Section / Rule", "IGST", "CGST", "SGST", "Total"],
            ["1", Paragraph("Input tax credit claimed in GSTR-3B exceeds ITC available in GSTR-2B "
                            "(May 2023: Rs.19,000; March 2024: Rs.30,000), excluding item 3.", SMALL),
             Paragraph("Section 16(2)(aa), 16(2)(c)", SMALL), inr(18000), inr(15500), inr(15500), inr(49000)],
            ["2", Paragraph("Output tax declared in GSTR-1 for January 2024 is higher than tax paid in GSTR-3B.", SMALL),
             Paragraph("Section 37, 39 r/w Rule 88C", SMALL), inr(0), inr(19200), inr(19200), inr(38400)],
            ["3", Paragraph("ITC on invoice PC-555 dated 30-03-2023 (Prime Components, 29AAKFP3321R1ZX) "
                            "availed in GSTR-3B for December 2023, after the time limit.", SMALL),
             Paragraph("Section 16(4)", SMALL), inr(21600), inr(0), inr(0), inr(21600)],
            ["4", Paragraph("Interest on the above amounts from the due date until the date of payment.", SMALL),
             Paragraph("Section 50", SMALL), "As applicable", "", "", "To be computed"],
            ["", Paragraph("<b>Total tax</b>", SMALL), "", inr(39600), inr(34700), inr(34700), inr(109000)]]
    s.append(table(rows, [9 * mm, 66 * mm, 30 * mm, 18 * mm, 18 * mm, 18 * mm, 21 * mm], align_right_from=3, font=8))
    s.append(Spacer(1, 8))
    s.append(Paragraph(
        "If no satisfactory explanation is furnished within the period stated above, or if the explanation is "
        "not found acceptable, action may be initiated under section 73 of the Act without further notice.", P))
    s.append(Spacer(1, 18))
    s.append(Paragraph(f"Signature: ____________<br/>Name: A. B. Patil (fictional)<br/>{NOTICE['officer']}", P))
    return s


# ------------------------------------------------------------------ invoices
def invoice(title, seller, seller_gstin, seller_addr, buyer, buyer_gstin, inv_no, inv_date, items, tax, place):
    rows = [["Sl.", "Description", "HSN/SAC", "Qty", "Rate", "Taxable value"]]
    taxable = 0
    for i, (desc, hsn, qty, rate) in enumerate(items, 1):
        v = qty * rate; taxable += v
        rows.append([str(i), desc, hsn, str(qty), inr(rate), inr(v)])
    rows.append(["", "Taxable value", "", "", "", inr(taxable)])
    total = taxable
    for name, pct, amt in tax:
        rows.append(["", f"{name} @ {pct}% (sample rate)", "", "", "", inr(amt)]); total += amt
    rows.append(["", "Invoice total", "", "", "", inr(total)])
    t = table(rows, [10 * mm, 72 * mm, 22 * mm, 14 * mm, 26 * mm, 36 * mm], align_right_from=3)
    t.setStyle(TableStyle([("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                           ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#F2F5F9"))]))
    head = table([[Paragraph(f"<b>{seller}</b><br/>{seller_addr}<br/>GSTIN: {seller_gstin}", P),
                   Paragraph(f"<b>TAX INVOICE</b><br/>Invoice No: {inv_no}<br/>Date: {inv_date}<br/>"
                             f"Place of supply: {place}", P)],
                  [Paragraph(f"<b>Bill to:</b> {buyer}<br/>GSTIN: {buyer_gstin}", P), ""]],
                 [110 * mm, 70 * mm], header=False)
    return [Paragraph(title, H2), head, Spacer(1, 6), t, Spacer(1, 4),
            Paragraph("Declaration: fictional invoice for testing. Not valid for any tax purpose.", SMALL),
            Spacer(1, 14)]


def build_case_pdf():
    doc = SimpleDocTemplate(str(HERE / "sample_gst_case_shubh_engineering.pdf"), pagesize=A4,
                            leftMargin=15 * mm, rightMargin=15 * mm, topMargin=15 * mm, bottomMargin=18 * mm,
                            title="Sample GST case file - Shubh Engineering Works (fictional)")
    s = [Paragraph("Sample GST case file", H1),
         Paragraph(f"{TAXPAYER['name']} &nbsp;|&nbsp; GSTIN {TAXPAYER['gstin']} &nbsp;|&nbsp; FY 2023-24", P),
         Spacer(1, 6),
         Paragraph("A fictional customer file for testing the GST Notice Assistant end to end. It contains a "
                   "scrutiny notice, the returns reconciliation, charts, a matching diagram and tax invoices. "
                   "The figures in every section agree with each other and with the CSV files in this folder.", P),
         Paragraph("Contents", H2),
         table([["Section", "What it tests"],
                ["1. Taxpayer profile", "Entity extraction"],
                ["2. ASMT-10 notice (specimen)", "Notice classification, allegation extraction, amounts"],
                ["3. Charts", "Reading data from images"],
                ["4. Reconciliation statements", "Table extraction, arithmetic checks"],
                ["5. Matching diagram", "Understanding a flow diagram"],
                ["6. Tax invoices", "Invoice field extraction, tax arithmetic"]], [70 * mm, 110 * mm]),
         Paragraph("1. Taxpayer profile", H2),
         table([[k.title(), v] for k, v in TAXPAYER.items()], [40 * mm, 140 * mm], header=False),
         PageBreak(), Paragraph("2. Notice received", H2)]
    s += notice_story()
    s += [PageBreak(), Paragraph("3. Charts", H2), chart("itc"), Spacer(1, 6), chart("out"),
          Paragraph("Red figures show the monthly difference. The January and February outward-tax differences "
                    "cancel out over the year; the ITC differences fall in May 2023, December 2023 and March 2024.", P),
          PageBreak(), Paragraph("4. Reconciliation statements (Rs.)", H2)]
    rows = [["Month", "GSTR-1 tax", "GSTR-3B tax", "Diff", "GSTR-2B ITC", "GSTR-3B ITC", "Diff"]]
    for m, o1, o3, i2, i3 in zip(MONTHS, OUT, OUT_3B, ITC, ITC_3B):
        rows.append([m, inr(o1), inr(o3), inr(o1 - o3), inr(i2), inr(i3), inr(i3 - i2)])
    rows.append(["Total", inr(sum(OUT)), inr(sum(OUT_3B)), inr(sum(OUT) - sum(OUT_3B)),
                 inr(sum(ITC)), inr(sum(ITC_3B)), inr(sum(ITC_3B) - sum(ITC))])
    t = table(rows, [20 * mm, 27 * mm, 27 * mm, 21 * mm, 28 * mm, 28 * mm, 22 * mm], align_right_from=1, font=8)
    t.setStyle(TableStyle([("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")]))
    s += [t, Spacer(1, 6), Paragraph("Invoices under review (extract of purchase register)", H2)]
    rows = [["Supplier", "GSTIN", "Invoice", "Date", "IGST", "CGST", "SGST", "Claimed in 3B", "Status"]]
    for g, n, i, d, ig, cg, sg, cl, stt in PURCHASES:
        rows.append([n, g, i, d, inr(ig), inr(cg), inr(sg), cl, stt])
    s.append(table(rows, [27 * mm, 27 * mm, 20 * mm, 16 * mm, 17 * mm, 17 * mm, 17 * mm, 21 * mm, 18 * mm], align_right_from=4, font=7))
    s += [Spacer(1, 6), Paragraph("Same invoices as reflected in GSTR-2B", H2)]
    rows = [["GSTIN", "Invoice", "Date", "IGST", "CGST", "SGST", "2B period"]]
    for g, i, d, ig, cg, sg, p in GSTR2B:
        rows.append([g, i, d, inr(ig), inr(cg), inr(sg), p])
    s.append(table(rows, [32 * mm, 26 * mm, 20 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm], align_right_from=3, font=7.5))
    s += [PageBreak(), Paragraph("5. Matching diagram", H2), flow_diagram(),
          Paragraph("6. Tax invoices", H2)]
    s += invoice("Purchase invoice: Deccan Bearings (appears in GSTR-2B of April 2024)", "Deccan Bearings Pvt. Ltd.",
                 "27AAKCD7781M1Z4", "Gat No. 212, Chakan, Pune 410501", TAXPAYER["name"], TAXPAYER["gstin"],
                 "DB/2324/119", "28-03-2024", [("Taper roller bearing assembly", "8482", 500, 500.00)],
                 [("CGST", 6, 15000), ("SGST", 6, 15000)], "Maharashtra (27)")
    s += [PageBreak()]
    s += invoice("Purchase invoice: Metro Logistics (supplier registration cancelled)", "Metro Logistics",
                 "24AAGCM4521L1ZQ", "Ring Road, Surat, Gujarat 395002", TAXPAYER["name"], TAXPAYER["gstin"],
                 "ML/23/889", "18-05-2023", [("Freight and handling, Surat to Nashik", "9965", 1, 100000.00)],
                 [("IGST", 18, 18000)], "Maharashtra (27)")
    s += invoice("Sales invoice: reported in GSTR-1 for January 2024, tax paid in GSTR-3B for February 2024",
                 TAXPAYER["name"], TAXPAYER["gstin"], TAXPAYER["address"], "Krishi Yantra Distributors",
                 "27AAHFK2290C1Z3", "SEW/23-24/0912", "29-01-2024", [("Rotavator blade set", "8432", 400, 800.00)],
                 [("CGST", 6, 19200), ("SGST", 6, 19200)], "Maharashtra (27)")
    doc.build(s, onFirstPage=watermark, onLaterPages=watermark)


def build_notice_pdf():
    doc = SimpleDocTemplate(str(HERE / "notice_asmt10_shubh.pdf"), pagesize=A4, leftMargin=15 * mm,
                            rightMargin=15 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                            title="Specimen ASMT-10 - fictional")
    doc.build(notice_story(), onFirstPage=watermark, onLaterPages=watermark)


def build_notice_scan():
    """Rasterise the notice and make it look like a phone photo of a printout."""
    import pymupdf
    from PIL import Image as PILImage, ImageFilter, ImageEnhance
    page = pymupdf.open(HERE / "notice_asmt10_shubh.pdf")[0]
    img = PILImage.open(io.BytesIO(page.get_pixmap(dpi=130).tobytes("png"))).convert("L")
    img = img.rotate(1.3, expand=True, fillcolor=235).filter(ImageFilter.GaussianBlur(0.6))
    img = ImageEnhance.Brightness(img).enhance(0.93)
    img.save(HERE / "notice_asmt10_shubh_scan.jpg", quality=72)


if __name__ == "__main__":
    write_csvs(); build_case_pdf(); build_notice_pdf(); build_notice_scan()
    print("Created: returns_summary.csv, purchase_register.csv, gstr2b_invoices.csv,")
    print("         sample_gst_case_shubh_engineering.pdf, notice_asmt10_shubh.pdf, notice_asmt10_shubh_scan.jpg")
