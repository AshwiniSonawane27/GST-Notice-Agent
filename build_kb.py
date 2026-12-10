"""Build the knowledge base from official sources listed in law_library/manifest.csv.

    python build_kb.py              index every PDF in law_library/ (skips unchanged files)
    python build_kb.py --download   first download rows that have a url but no local file
    python build_kb.py --rebuild    clear the knowledge base and index everything again
    python build_kb.py --check      show what would be indexed, change nothing
    python build_kb.py --init       add a row to manifest.csv for every PDF that has none
                                    (with auto-detected values), so you only edit, not type

Manifest columns: file, law, kind, as_on (YYYY-MM-DD), publisher, url, notes
  kind  = act | rules | amendment | forms | notification | circular | other
  as_on = for Acts/Rules: the date the text is updated to; for amending Acts: date of enactment;
          for notifications/circulars: date of issue.
PDFs in the folder without a manifest row are indexed with auto-detected details and a warning."""
import argparse
import csv
import hashlib
import sys
from datetime import date
from pathlib import Path

LIBRARY = Path(__file__).parent / "law_library"
MANIFEST = LIBRARY / "manifest.csv"
FIELDS = ["file", "law", "kind", "as_on", "publisher", "url", "notes"]


def read_manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        return [{k: (row.get(k) or "").strip() for k in FIELDS} for row in csv.DictReader(f)
                if (row.get("file") or "").strip() and not row["file"].startswith("#")]


def download(rows: list[dict]) -> None:
    import requests
    for row in rows:
        path = LIBRARY / row["file"]
        if path.exists() or not row["url"]:
            continue
        print(f"Downloading {row['file']} from {row['url']}")
        try:
            r = requests.get(row["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0 (GST-KB-builder)"})
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                print("  Skipped: the link did not return a PDF. Download it in your browser instead.")
                continue
            path.write_bytes(r.content)
            print(f"  Saved {len(r.content) // 1024} KB")
        except Exception as e:
            print(f"  Failed: {e}. Download it in your browser and save it as law_library/{row['file']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--init", action="store_true")
    args = ap.parse_args()

    LIBRARY.mkdir(exist_ok=True)
    rows = read_manifest()
    if args.download:
        download(rows)

    from ingest import build_chunks, inspect_pdf  # imported late so --help is fast

    by_file = {r["file"].lower(): r for r in rows}

    if args.init:
        new_rows = []
        for pdf in sorted(LIBRARY.glob("*.pdf")):
            if pdf.name.lower() in by_file:
                continue
            info = inspect_pdf(pdf.read_bytes(), pdf.name)
            new_rows.append({"file": pdf.name, "law": info["law"], "kind": info["kind"],
                             "as_on": info["as_on"].isoformat() if info["as_on"] else "",
                             "publisher": "", "url": "", "notes": "auto-detected: please check"})
        write_header = not MANIFEST.exists() or MANIFEST.stat().st_size == 0
        with MANIFEST.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if write_header:
                w.writeheader()
            w.writerows(new_rows)
        for r in new_rows:
            print(f"ADDED    {r['file']}: {r['law']} {r['kind']} {r['as_on'] or '(no date found)'}")
        print(f"{len(new_rows)} rows added to {MANIFEST.name}. Open it, check each row, fill in "
              "publisher and any missing dates, then run: python build_kb.py")
        return 0
    pdfs = sorted(LIBRARY.glob("*.pdf"))
    missing = [r["file"] for r in rows if not (LIBRARY / r["file"]).exists()]
    for m in missing:
        print(f"MISSING  {m} is in the manifest but not in law_library/")

    plan = []
    for pdf in pdfs:
        data = pdf.read_bytes()
        row = by_file.get(pdf.name.lower())
        info = inspect_pdf(data, pdf.name)
        if row:
            kind = row["kind"] or info["kind"]
            law = row["law"] or info["law"]
            as_on = date.fromisoformat(row["as_on"]) if row["as_on"] else info["as_on"]
            publisher, url = row["publisher"], row["url"]
        else:
            kind, law, as_on, publisher, url = info["kind"], info["law"], info["as_on"], "", ""
            print(f"WARNING  {pdf.name} has no manifest row; using detected values "
                  f"({law} {kind}, as on {as_on or 'unknown'}). Add a row to confirm them.")
        if not as_on:
            print(f"WARNING  {pdf.name} has no date, so version checks can't use it.")
        plan.append((pdf.name, data, kind, law, as_on, publisher, url))
        print(f"PLAN     {pdf.name:55} {law:8} {kind:12} {as_on or '-'}  {publisher}")

    if args.check:
        return 0
    if not plan:
        print("No PDFs found. Put official PDFs in law_library/ and list them in manifest.csv.")
        return 1

    from rag import KnowledgeBase
    kb = KnowledgeBase()
    if args.rebuild:
        for d in kb.documents():
            kb.delete(d["doc_id"])
        print("Cleared the knowledge base.")
    added = skipped = 0
    for name, data, kind, law, as_on, publisher, url in plan:
        doc_id = hashlib.sha1(data).hexdigest()[:12]
        if not args.rebuild and kb.has_doc(doc_id):
            skipped += 1
            continue
        _, chunks = build_chunks(data, name, kind, law, as_on, publisher, url)
        print(f"INDEXED  {name}: {kb.add(doc_id, chunks)} passages")
        added += 1
    print(f"\nDone. {added} indexed, {skipped} unchanged. "
          f"{len(kb.documents())} documents in the knowledge base.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
