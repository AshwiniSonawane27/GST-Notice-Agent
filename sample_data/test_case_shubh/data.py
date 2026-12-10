"""Fictional test case data (shared by the CSVs and the PDF). Nothing here is real."""
TAXPAYER = {
    "name": "Shubh Engineering Works", "gstin": "27ABCFS4821K1ZP",
    "address": "Plot C-14, MIDC Ambad, Nashik, Maharashtra 422010",
    "constitution": "Partnership firm", "business": "Manufacture of agricultural machinery parts",
    "contact": "accounts@shubh-engg.example",
}
NOTICE = {
    "form": "FORM GST ASMT-10", "ref": "ASMT10/NSK-II/2026/0457", "date": "12-10-2026",
    "reply_by": "11-11-2026", "officer": "Superintendent (Fictional), Range-II, Nashik Division",
    "period": "April 2023 to March 2024 (FY 2023-24)",
}
MONTHS = ["2023-04", "2023-05", "2023-06", "2023-07", "2023-08", "2023-09",
          "2023-10", "2023-11", "2023-12", "2024-01", "2024-02", "2024-03"]
OUT = [184200, 176500, 192300, 188900, 201400, 195600, 210800, 199300, 205700, 214500, 187600, 221900]
ITC = [96400, 92100, 101800, 98700, 104300, 99600, 108200, 103900, 106400, 110200, 97800, 112600]
OUT_3B = OUT.copy(); OUT_3B[9] -= 38400; OUT_3B[10] += 38400        # Jan short, Feb excess
ITC_3B = ITC.copy(); ITC_3B[1] += 19000; ITC_3B[8] += 21600; ITC_3B[11] += 30000

PURCHASES = [  # invoices under review (extract of the purchase register)
    # gstin, name, inv, date, igst, cgst, sgst, claimed_on, status
    ("27AAACR5055K1Z7", "Ravi Steel Traders", "RST/0451", "05-05-2023", 0, 9000, 9000, "20-06-2023", "Active"),
    ("27AABCS1429B1ZB", "Shree Packaging", "SP-1102", "12-05-2023", 0, 4500, 4500, "20-06-2023", "Active"),
    ("24AAGCM4521L1ZQ", "Metro Logistics", "ML/23/889", "18-05-2023", 18000, 0, 0, "20-06-2023", "Cancelled"),
    ("27AADFK7788P1Z2", "Kumar Electricals", "KE0078", "22-05-2023", 0, 2500, 2500, "20-06-2023", "Active"),
    ("29AAKFP3321R1ZX", "Prime Components", "PC-555", "30-03-2023", 21600, 0, 0, "20-12-2023", "Active"),
    ("27AAFFN4410Q1Z6", "Nashik Tools", "NT-882", "14-09-2023", 0, 6300, 6300, "20-10-2023", "Active"),
    ("27AAKCD7781M1Z4", "Deccan Bearings", "DB/2324/119", "28-03-2024", 0, 15000, 15000, "20-04-2024", "Active"),
]
GSTR2B = [  # same invoices as reflected in GSTR-2B (supplier-side data)
    ("27AAACR5055K1Z7", "RST-451", "05-05-2023", 0, 9000, 9000, "2023-05"),
    ("27AABCS1429B1ZB", "SP-1102", "12-05-2023", 0, 4000, 4000, "2023-05"),
    ("27AADFK7788P1Z2", "KE78", "22-05-2023", 0, 2500, 2500, "2023-05"),
    ("27AAFFN4410Q1Z6", "NT-882", "14-09-2023", 0, 6300, 6300, "2023-09"),
    ("27AAKCD7781M1Z4", "DB/2324/119", "28-03-2024", 0, 15000, 15000, "2024-04"),  # filed late
]
