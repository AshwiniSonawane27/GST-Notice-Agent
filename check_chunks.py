"""Check how the knowledge-base PDFs are split into chunks. Needs no AI model and no ChromaDB.

    python check_chunks.py                 summary: chunks per volume, sections and rules found
    python check_chunks.py --section 16    print every chunk for CGST Section 16 (bare text + commentary)
    python check_chunks.py --rule 142      print every chunk for CGST Rule 142
    python check_chunks.py --law IGST --section 10
    python check_chunks.py --find "thirtieth day of November"   chunks containing this text
    python check_chunks.py --csv           write all chunks to data/chunks_check.csv (open in Excel)
    python check_chunks.py --kb            also compare with what is stored in the knowledge base"""
import argparse
import collections
import csv
import re
import sys
from datetime import date
from pathlib import Path

from build_kb import LIBRARY, read_manifest
from ingest import build_chunks, inspect_pdf


def load_chunks() -> list:
    rows = {r["file"].lower(): r for r in read_manifest()}
    out = []
    for pdf in sorted(LIBRARY.glob("*.pdf")):
        row = rows.get(pdf.name.lower())
        data = pdf.read_bytes()
        if row:
            kind, law = row["kind"], row["law"]
            as_on = date.fromisoformat(row["as_on"]) if row["as_on"] else None
            publisher, url = row["publisher"], row["url"]
        else:
            info = inspect_pdf(data, pdf.name)
            kind, law, as_on, publisher, url = info["kind"], info["law"], info["as_on"], "", ""
        print(f"Reading {pdf.name} ...", flush=True)
        _, chunks = build_chunks(data, pdf.name, kind, law, as_on, publisher, url)
        out.extend(chunks)
    return out


def sort_key(n: str):
    m = re.match(r"(\d+)(.*)", n or "")
    return (int(m.group(1)), m.group(2)) if m else (10**6, n or "")


def summary(chunks: list) -> None:
    by_src = collections.defaultdict(list)
    for c in chunks:
        by_src[c.metadata["source"]].append(c)
    for src, cs in by_src.items():
        lens = [len(c.text) for c in cs]
        print(f"\n=== {src}: {len(cs)} chunks | average {sum(lens) // len(lens)} chars | "
              f"shortest {min(lens)} | longest {max(lens)}")
        kinds = collections.Counter((c.metadata["law"], c.metadata["kind"]) for c in cs)
        for (law, kind), n in sorted(kinds.items()):
            nums = sorted({c.metadata["section"] for c in cs
                           if c.metadata["law"] == law and c.metadata["kind"] == kind}, key=sort_key)
            word = {"act": "sections", "rules": "rules", "commentary": "commentary on sections"}.get(kind, kind)
            print(f"  {law:16} {kind:10} {n:5} chunks | {len(nums)} {word}: {' '.join(nums)}")
        tiny = [c for c in cs if len(c.text) < 200]
        nopage = [c for c in cs if not c.metadata.get("page")]
        print(f"  Very short chunks (<200 chars): {len(tiny)} | chunks without a page number: {len(nopage)}")


def show(chunks: list) -> None:
    for c in chunks:
        m = c.metadata
        print("\n" + "-" * 100)
        print(f"{m['source']} | Vol {m.get('volume', '-')} | book page {m['page']} | {m['law']} "
              f"{m['kind']} {m['section']} | part {m['part']} | {m['title']}")
        print("-" * 100)
        print(c.text)
    print(f"\n{len(chunks)} chunks shown.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section")
    ap.add_argument("--rule")
    ap.add_argument("--law", default="CGST")
    ap.add_argument("--find")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--kb", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console: print ₹, — etc.

    chunks = load_chunks()
    if not chunks:
        print("No PDFs found in law_library/.")
        return 1

    if args.section or args.rule:
        num = (args.section or args.rule).upper()
        kinds = ("act", "commentary") if args.section else ("rules",)
        show([c for c in chunks if c.metadata["section"] == num and c.metadata["kind"] in kinds
              and c.metadata["law"].upper() == args.law.upper()])
    elif args.find:
        pat = re.compile(re.escape(args.find).replace(r"\ ", r"\s+"), re.I)
        show([c for c in chunks if pat.search(c.text)])
    else:
        summary(chunks)

    if args.csv:
        Path("data").mkdir(exist_ok=True)
        path = Path("data") / "chunks_check.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["source", "volume", "book_page", "law", "kind", "section", "part", "title",
                        "chars", "text"])
            for c in chunks:
                m = c.metadata
                w.writerow([m["source"], m.get("volume", ""), m["page"], m["law"], m["kind"],
                            m["section"], m["part"], m["title"], len(c.text), c.text])
        print(f"\nWrote {len(chunks)} chunks to {path}")

    if args.kb:
        from rag import KnowledgeBase
        kb = KnowledgeBase()
        print("\nIn the knowledge base:")
        for d in kb.documents():
            print(f"  {d['source']:45} {d['kind']:12} {d['chunks']:6} chunks  as on {d['as_on']}")
        print(f"Expected from the PDFs: {len(chunks)} chunks in total. "
              "If the numbers differ, run: python build_kb.py --rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
