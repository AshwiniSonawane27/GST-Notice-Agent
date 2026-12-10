"""Reconciliation of the taxpayer's own data, used as evidence for each allegation.

Data comes from a ReturnsDataSource. FileDataSource reads CSV/Excel exports today;
MCPDataSource is the plug-in point for pulling GSTR-1/3B/2B/9 and supplier GSTIN
status live through an MCP server (see README)."""
import io
import re
from datetime import date
from typing import Protocol

import pandas as pd

TAX_COLS = ["igst", "cgst", "sgst", "cess"]


def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    return df


def load_table(data: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        return _norm_cols(pd.read_excel(io.BytesIO(data)))
    return _norm_cols(pd.read_csv(io.BytesIO(data)))


def _tax(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in TAX_COLS if c in df.columns]
    if not cols and "total_tax" in df.columns:
        cols = ["total_tax"]
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)


def _inv_key(s: pd.Series) -> pd.Series:
    """Normalise invoice numbers: 'INV/001', 'inv-1' and 'INV 0001' all match."""
    return (s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
            .str.replace(r"(?<=[A-Z])0+(?=\d)", "", regex=True))


# ------------------------------------------------------------------ data sources
class ReturnsDataSource(Protocol):
    def returns_summary(self) -> pd.DataFrame | None: ...
    def purchase_register(self) -> pd.DataFrame | None: ...
    def gstr2b_invoices(self) -> pd.DataFrame | None: ...


class FileDataSource:
    def __init__(self, summary=None, purchases=None, gstr2b=None):
        self._summary, self._purchases, self._gstr2b = summary, purchases, gstr2b

    def returns_summary(self):
        return self._summary

    def purchase_register(self):
        return self._purchases

    def gstr2b_invoices(self):
        return self._gstr2b


class MCPDataSource:
    """Placeholder for live data via MCP (GSP/ASP API or a GST-portal MCP server).
    Implement the three methods to return DataFrames in the same column format as the
    sample CSVs; nothing else in the app needs to change."""

    def __init__(self, gstin: str, session=None):
        self.gstin, self.session = gstin, session

    def returns_summary(self):
        raise NotImplementedError("Connect an MCP server for GSTR-1/3B/2B data.")

    def purchase_register(self):
        raise NotImplementedError

    def gstr2b_invoices(self):
        raise NotImplementedError


# ------------------------------------------------------------------ checks
def summary_recon(df: pd.DataFrame) -> pd.DataFrame:
    """Period-wise GSTR-1 vs 3B (outward tax) and GSTR-2B vs 3B (ITC)."""
    out = pd.DataFrame({"period": df["period"].astype(str)})
    pairs = {"outward_gstr1_minus_3b": ("gstr1_output_tax", "gstr3b_output_tax"),
             "itc_3b_minus_2b": ("gstr3b_itc", "gstr2b_itc")}
    for name, (a, b) in pairs.items():
        if a in df.columns and b in df.columns:
            out[a] = pd.to_numeric(df[a], errors="coerce").fillna(0)
            out[b] = pd.to_numeric(df[b], errors="coerce").fillna(0)
            out[name] = (out[a] - out[b]).round(2)
    return out


def itc_deadline(invoice_date: date) -> date:
    """Section 16(4) as amended by Finance Act 2022: earlier of 30 November after the end of
    the invoice's financial year, or the annual return date. Earlier years had a different
    limit and Section 16(5)/(6) give relief in specific cases, so treat this as an indicator."""
    fy_end_year = invoice_date.year + (1 if invoice_date.month >= 4 else 0)
    return date(fy_end_year, 11, 30)


def invoice_recon(purchases: pd.DataFrame, gstr2b: pd.DataFrame) -> dict:
    """Invoice-by-invoice match of the purchase register against GSTR-2B."""
    p, b = purchases.copy(), gstr2b.copy()
    for d in (p, b):
        d["key"] = d["supplier_gstin"].astype(str).str.upper().str.strip() + "|" + _inv_key(d["invoice_no"])
        d["tax"] = _tax(d).round(2)
    extra = ["gstr2b_period"] if "gstr2b_period" in b.columns else []
    m = p.merge(b[["key", "tax"] + extra], on="key", how="outer", suffixes=("_books", "_2b"), indicator=True)

    not_in_2b = m[m["_merge"] == "left_only"]
    not_in_books = m[m["_merge"] == "right_only"]
    both = m[m["_merge"] == "both"]
    value_diff = both[(both["tax_books"] - both["tax_2b"]).abs() > 1]

    flags = []
    if "supplier_status" in p.columns:
        bad = p[p["supplier_status"].astype(str).str.lower().str.contains("cancel|suspend")]
        for _, r in bad.iterrows():
            flags.append({"check": "Supplier registration cancelled/suspended",
                          "supplier_gstin": r["supplier_gstin"], "invoice_no": r["invoice_no"],
                          "tax": r["tax"]})
    if {"invoice_date", "itc_claimed_date"} <= set(p.columns):
        inv = pd.to_datetime(p["invoice_date"], dayfirst=True, errors="coerce")
        clm = pd.to_datetime(p["itc_claimed_date"], dayfirst=True, errors="coerce")
        for i, r in p.iterrows():
            if pd.notna(inv[i]) and pd.notna(clm[i]):
                limit = itc_deadline(inv[i].date())
                if clm[i].date() > limit:
                    flags.append({"check": f"ITC possibly time-barred u/s 16(4) (limit {limit})",
                                  "supplier_gstin": r["supplier_gstin"],
                                  "invoice_no": r["invoice_no"], "tax": r["tax"]})

    if extra and "invoice_date" in p.columns:
        inv_month = pd.to_datetime(both["invoice_date"], dayfirst=True, errors="coerce").dt.strftime("%Y-%m")
        late = both[both["gstr2b_period"].astype(str) > inv_month.astype(str)]
        for _, r in late.iterrows():
            flags.append({"check": f"Reflected in GSTR-2B of a later period ({r['gstr2b_period']})",
                          "supplier_gstin": r["supplier_gstin"], "invoice_no": r["invoice_no"],
                          "tax": r["tax_books"]})

    def rows(df, cols):
        return df[[c for c in cols if c in df.columns]].to_dict("records")

    return {
        "books_invoices": len(p), "gstr2b_invoices": len(b), "matched": len(both),
        "itc_books": round(p["tax"].sum(), 2), "itc_2b": round(b["tax"].sum(), 2),
        "in_books_not_in_2b": rows(not_in_2b, ["supplier_gstin", "invoice_no", "tax_books"]),
        "in_2b_not_in_books": rows(not_in_books, ["key", "tax_2b"]),
        "value_mismatch": rows(value_diff, ["supplier_gstin", "invoice_no", "tax_books", "tax_2b"]),
        "flags": flags,
    }


def build_reconciliation(source: ReturnsDataSource) -> dict:
    result: dict = {}
    summary = source.returns_summary()
    if summary is not None and "period" in summary.columns:
        result["summary"] = summary_recon(summary)
    purchases, g2b = source.purchase_register(), source.gstr2b_invoices()
    if purchases is not None and g2b is not None:
        result["invoices"] = invoice_recon(purchases, g2b)
    return result


def recon_as_text(recon: dict, max_rows: int = 25) -> str:
    """Compact text version of the reconciliation for the model's context."""
    if not recon:
        return "No returns data was provided, so no reconciliation is available."
    parts = []
    if "summary" in recon:
        parts.append("PERIOD-WISE SUMMARY (amounts in Rs.)\n" + recon["summary"].to_string(index=False))
    if "invoices" in recon:
        r = recon["invoices"]
        parts.append(
            f"INVOICE MATCH: books {r['books_invoices']} invoices / ITC Rs.{r['itc_books']:,.2f}; "
            f"GSTR-2B {r['gstr2b_invoices']} invoices / ITC Rs.{r['itc_2b']:,.2f}; matched {r['matched']}.")
        for name in ("in_books_not_in_2b", "in_2b_not_in_books", "value_mismatch", "flags"):
            items = r[name]
            if items:
                parts.append(f"{name.upper()} ({len(items)}):\n" + pd.DataFrame(items[:max_rows]).to_string(index=False))
    return "\n\n".join(parts)
