"""Vector knowledge base (ChromaDB + local embeddings) with exact section lookup
and version-aware selection of law text."""
import re
from dataclasses import dataclass
from datetime import date

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

from config import settings
from hybrid import load_bm25, rerank, rrf
from ingest import Chunk
from tracing import span

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # for BGE models


@dataclass
class Hit:
    text: str
    meta: dict
    score: float = 0.0

    @property
    def label(self) -> str:
        m = self.meta
        book = m.get("doc_kind") == "commentary"
        if m.get("kind") == "commentary" and not m.get("volume"):  # commentary other than ICAI BGM
            return (f"COMMENTARY (not law): {m.get('source')} p.{m.get('page')} | "
                    f"as on {m.get('as_on') or 'date unknown'}")
        if m.get("kind") == "commentary":
            return (f"COMMENTARY (not law): ICAI Background Material on GST, Vol {m.get('volume', '')} "
                    f"p.{m.get('page')} | on {m.get('law', '')} Section {m.get('section', '')}: "
                    f"{m.get('title', '')[:70]} | as on {m.get('as_on') or 'date unknown'}")
        kind = {"act": "Section", "rules": "Rule"}.get(m.get("kind"), "")
        where = f"{m.get('law', '')} {m.get('kind', '').title()}"
        if m.get("section"):
            where += f", {kind} {m['section']}"
            if m.get("title"):
                where += f" ({m['title'][:70]})"
        as_on = m.get("as_on") or "date unknown"
        dated = "enacted" if m.get("kind") == "amendment" else "text as on"
        if book:  # bare text reproduced in the ICAI book
            return (f"{where} | {dated} {as_on} | bare text as printed in ICAI Background Material "
                    f"on GST, Vol {m.get('volume', '')} p.{m.get('page')}")
        pub = f" ({m['publisher']})" if m.get("publisher") else ""
        return f"{where} | {dated} {as_on} | {m.get('source')}{pub} p.{m.get('page')}"

    @property
    def key(self) -> tuple:
        """Unique id of a passage (section 16 and rule 16 can sit in the same book)."""
        m = self.meta
        return (m["doc_id"], m.get("kind"), m.get("law"), m.get("section"), m.get("part"))


def law_hint(text: str) -> str | None:
    """Which Act a question is about, when it says so. None means CGST (the default)."""
    t = text.lower()
    if re.search(r"\bigst\b|integrated goods", t):
        return "IGST"
    if re.search(r"\butgst\b|union territory goods", t):
        return "UTGST"
    if re.search(r"compensation (cess|to states)|\bcess act", t):
        return "GST Compensation"
    return None


def parse_refs(text: str) -> list[tuple[str, str]]:
    """'Section 16(4)', 'Sections 73 or 74 (or 74A)', 'Rule 42/43', 'Rule 88C'
    -> [('act','16'), ('act','73'), ('act','74'), ('act','74A'), ('rules','42'), ...]"""
    item = r"\d{1,3}[A-Z]{0,2}(?:\s?\(\w{1,4}\))*"
    sep = r"\s*(?:,|/|&|\band\b|\bor\b|\(or)\s*"
    pattern = re.compile(rf"(?:\b|(?<=\s))(sec(?:tion)?s?|u/s|rules?)\.?\s*({item}(?:{sep}{item})*)", re.I)
    refs: list[tuple[str, str]] = []
    for m in pattern.finditer(text):
        kind = "rules" if m.group(1).lower().startswith("rule") else "act"
        for num in re.findall(r"(?<![\w(])(\d{1,3}[A-Z]{0,2})(?![\w)])", m.group(2)):
            ref = (kind, num.upper())
            if ref not in refs:
                refs.append(ref)
    return refs


class KnowledgeBase:
    def __init__(self, path: str | None = None, embed_model: str | None = None):
        self.client = chromadb.PersistentClient(
            path=path or settings.chroma_path,
            settings=ChromaSettings(anonymized_telemetry=False))
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model or settings.embed_model)
        self.col = self.client.get_or_create_collection(
            "gst_law", embedding_function=self.ef, metadata={"hnsw:space": "cosine"})
        self._bm25 = None  # built on first keyword search, rebuilt when documents change

    # ------------------------------------------------------------ management
    def add(self, doc_id: str, chunks: list[Chunk], batch: int = 64) -> int:
        self.delete(doc_id)  # re-indexing the same file replaces it
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            self.col.add(ids=[f"{doc_id}:{i + j}" for j in range(len(part))],
                         documents=[c.text for c in part],
                         metadatas=[c.metadata for c in part])
        self._bm25 = None
        return len(chunks)

    def delete(self, doc_id: str) -> None:
        self.col.delete(where={"doc_id": doc_id})
        self._bm25 = None

    def documents(self) -> list[dict]:
        got = self.col.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for m in got["metadatas"]:
            book = m.get("doc_kind") == "commentary"
            d = docs.setdefault(m["doc_id"], {
                "doc_id": m["doc_id"], "source": m["source"], "law": "GST" if book else m["law"],
                "kind": m.get("doc_kind") or m["kind"], "as_on": m.get("as_on", ""),
                "publisher": m.get("publisher", ""), "chunks": 0})
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: (d["law"], d["kind"], d["as_on"]))

    def has_doc(self, doc_id: str) -> bool:
        return bool(self.col.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def newest_as_on(self) -> date | None:
        dates = [d["as_on"] for d in self.documents() if d["as_on"]]
        return date.fromisoformat(max(dates)) if dates else None

    # ------------------------------------------------------------ retrieval
    def search(self, query: str, k: int = 6, where: dict | None = None) -> list[Hit]:
        if self.col.count() == 0:
            return []
        res = self.col.query(query_texts=[QUERY_PREFIX + query], n_results=k, where=where)
        return [Hit(t, m, 1 - d) for t, m, d in
                zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

    def keyword_search(self, query: str, k: int = 6, where: dict | None = None) -> list[Hit]:
        """BM25 keyword search (exact tokens like DRC-06, ASMT-10, 16(2)(aa))."""
        if self.col.count() == 0:
            return []
        if self._bm25 is None:
            self._bm25 = load_bm25(self.col)
        idx = self._bm25
        return [Hit(idx.docs[i], idx.metas[i], sc) for i, sc in idx.search(query, k, where)]

    def hybrid_search(self, query: str, k: int = 6, where: dict | None = None) -> list[Hit]:
        """Vector search + BM25, fused with Reciprocal Rank Fusion. Falls back to vectors only
        when HYBRID_SEARCH=0."""
        dense = self.search(query, k=k * 3, where=where)
        if not settings.hybrid_search:
            return dense[:k]
        try:
            sparse = self.keyword_search(query, k=k * 3, where=where)
        except Exception as e:
            print(f"[bm25] keyword search failed, using vectors only: {e}")
            return dense[:k]
        pool = {h.key: h for h in sparse}
        pool.update({h.key: h for h in dense})
        fused = rrf([[h.key for h in dense], [h.key for h in sparse]])
        out = sorted(pool.values(), key=lambda h: -fused[h.key])[:k]
        for h in out:
            h.score = round(fused[h.key], 5)
        return out

    def neighbours(self, hit: Hit, before: int = 0, after: int = 1) -> list[Hit]:
        """Adjacent chunks of the same section (small-to-big: a matched chunk plus the text
        that follows it, so a clause is not read without its proviso)."""
        m = hit.meta
        part = m.get("part")
        if part is None or not m.get("section"):
            return []
        wanted = [p for p in range(part - before, part + after + 1) if p != part and p >= 0]
        if not wanted:
            return []
        got = self.col.get(where={"$and": [{"doc_id": m["doc_id"]}, {"kind": m["kind"]},
                                           {"law": m["law"]}, {"section": m["section"]},
                                           {"part": {"$in": wanted}}]},
                           include=["documents", "metadatas"])
        return [Hit(t, mm, hit.score) for t, mm in zip(got["documents"], got["metadatas"])]

    def section(self, kind: str, number: str, period_end: date | None = None,
                law: str | None = None) -> list[Hit]:
        """Exact lookup of a section/rule. If several versions are indexed, pick the version
        that best matches the tax period: the earliest text dated on/after the period end
        (closest to what applied then), otherwise the newest available."""
        cond = [{"kind": kind}, {"section": number}]
        if law:
            cond.append({"law": law})
        got = self.col.get(where={"$and": cond}, include=["documents", "metadatas"])
        if not got["ids"]:
            return []
        pairs = list(zip(got["documents"], got["metadatas"]))
        if not law and any(m.get("law") == "CGST" for _, m in pairs):
            # the ICAI book holds CGST, IGST, UTGST and Compensation Acts: "Section 2" means CGST
            pairs = [(t, m) for t, m in pairs if m.get("law") == "CGST"]
        by_doc: dict[str, list[Hit]] = {}
        for t, m in pairs:
            by_doc.setdefault(m["doc_id"], []).append(Hit(t, m, 1.0))
        versions = sorted(by_doc.values(), key=lambda hs: hs[0].meta.get("as_on") or "0000")
        chosen = versions[-1]
        if period_end:
            after = [v for v in versions if (v[0].meta.get("as_on") or "0000") >= period_end.isoformat()]
            if after:
                chosen = after[0]
        return sorted(chosen, key=lambda h: h.meta["part"])

    def amendments_for(self, kind: str, number: str, period_end: date | None = None,
                       k: int = 4) -> list[Hit]:
        """Passages of amending Acts / notifications that change this section or rule,
        enacted on or before the end of the tax period (if given), oldest first."""
        word = "section" if kind == "act" else "rule"
        try:
            found = self.search(f"amendment of {word} {number}", k=k * 4,
                                where={"kind": {"$in": ["amendment", "notification"]}})
        except Exception:
            return []
        pat = re.compile(rf"\b{word}s?\s+{re.escape(number)}(?![0-9A-Z])", re.I)
        out = [h for h in found if pat.search(h.text)]
        if period_end:
            out = [h for h in out if not h.meta.get("as_on") or h.meta["as_on"] <= period_end.isoformat()]
        return sorted(out, key=lambda h: h.meta.get("as_on") or "")[:k]

    def best_parts(self, parts: list[Hit], query: str, n: int) -> list[Hit]:
        """A long section has many chunks. Keep the first one (heading) plus the chunks most
        relevant to the question, in reading order."""
        if len(parts) <= n:
            return parts
        m = parts[0].meta
        try:  # vectors + BM25 inside the section: BM25 finds the clause with the exact words/figures
            ranked = self.hybrid_search(query, k=min(len(parts), 20), where={"$and": [
                {"doc_id": m["doc_id"]}, {"kind": m["kind"]}, {"section": m["section"]},
                {"law": m["law"]}]})
        except Exception:
            return parts[:n]
        best = [h.meta["part"] for h in ranked if h.meta["part"] != 0][:n - 1]
        keep = {0, *best}
        return [h for h in parts if h.meta["part"] in keep][:n]

    def commentary_for(self, kind: str, number: str, query: str, k: int = 2) -> list[Hit]:
        """ICAI commentary (explanation, issues, FAQs, case laws) most relevant to the query,
        for a cited section; for a rule, commentary passages that mention that rule."""
        try:
            if kind == "act":
                cond = [{"kind": "commentary"}, {"section": number}]
                if law_hint(query):
                    cond.append({"law": law_hint(query)})
                return self.hybrid_search(query, k=k, where={"$and": cond})
            found = self.hybrid_search(f"rule {number} {query}", k=k * 5, where={"kind": "commentary"})
        except Exception:
            return []
        pat = re.compile(rf"\brules?\s+{re.escape(number)}(?![0-9A-Z])", re.I)
        return [h for h in found if pat.search(h.text)][:k]

    def related_docs_for(self, kind: str, number: str, query: str, k: int = 2) -> list[Hit]:
        """Circulars, FAQs, forms and other uploaded documents that mention the cited section or
        rule. They have no section tag (they discuss many provisions), so search by meaning and
        keep passages that name the provision."""
        word = "section" if kind == "act" else "rule"
        try:
            found = self.hybrid_search(f"{word} {number} {query}", k=k * 6, where={"$and": [
                {"kind": {"$in": ["circular", "forms", "other", "commentary"]}},
                {"section": ""}]})  # untagged passages: never the ICAI book's own sections
        except Exception:
            return []
        pat = re.compile(rf"\b{word}s?\s+{re.escape(number)}(?![0-9A-Z])", re.I)
        return [h for h in found if pat.search(h.text)][:k]

    def retrieve_for(self, query: str, refs: list[tuple[str, str]], period_end: date | None,
                     k: int = 6, max_section_chunks: int = 4, commentary_per_ref: int = 2,
                     extra_queries: list[str] | None = None) -> list[Hit]:
        """Retrieval pipeline:
        1. PINNED  - exact text of every cited section/rule (version for the tax period) and the
                     amendments to it. Always kept, in this order: it is the law itself.
        2. CANDIDATES - ICAI commentary on the cited provisions, circulars/other uploads that
                     mention them, and a hybrid (BM25 + vector) search for the question and any
                     extra search queries.
        3. RERANK  - a cross-encoder scores every candidate against the question; the best k
                     (+ commentary slots) follow the pinned passages.
        4. MERGE   - adjacent chunks of the same section are joined into one passage."""
        with span("retrieve", query=query, refs=refs, period_end=str(period_end)) as sp:
            pinned, cands, seen = [], [], set()

            def add(target, hs):
                for h in hs:
                    if h.key not in seen:
                        seen.add(h.key)
                        target.append(h)

            law = law_hint(query)
            for kind, num in refs:
                add(pinned, self.best_parts(self.section(kind, num, period_end, law), query,
                                            max_section_chunks))
                add(pinned, self.amendments_for(kind, num, period_end))
                if commentary_per_ref:
                    add(cands, self.commentary_for(kind, num, query, commentary_per_ref + 1))
                add(cands, self.related_docs_for(kind, num, query))
            queries = [query] + [q for q in (extra_queries or []) if q and q != query]
            if len(queries) == 1:
                add(cands, self.hybrid_search(query, k=settings.rerank_candidates))
            else:  # several search queries (query planning): fuse their rankings
                lists = [self.hybrid_search(q, k=max(8, settings.rerank_candidates // 2)) for q in queries]
                pool = {h.key: h for lst in lists for h in lst}
                fused = rrf([[h.key for h in lst] for lst in lists])
                add(cands, sorted(pool.values(), key=lambda h: -fused[h.key]))
            n_keep = k + commentary_per_ref * max(len(refs), 1)
            if settings.rerank:
                with span("rerank", candidates=len(cands)):
                    cands = rerank(query, cands[:max(settings.rerank_candidates, n_keep)])
            hits = merge_adjacent(pinned + cands[:n_keep])
            sp["output"] = [f"{h.label[:90]} | score {h.score:.3f}" for h in hits]
        return hits


def merge_adjacent(hits: list[Hit]) -> list[Hit]:
    """Join consecutive chunks (part n and n+1) of the same section into one passage, so the
    model reads a provision in one piece and the repeated chunk header is not wasted."""
    out: list[Hit] = []
    index: dict[tuple, Hit] = {}
    for h in hits:
        m = h.meta
        base = (m.get("doc_id"), m.get("kind"), m.get("law"), m.get("section"))
        prev = index.get(base + (m.get("part", -9) - 1,))
        if prev is not None and m.get("section"):
            body = h.text.split("\n", 1)[1] if "\n" in h.text else h.text
            prev.text = prev.text + "\n" + body
            prev.meta = {**prev.meta, "parts_merged": prev.meta.get("parts_merged", 1) + 1}
            index[base + (m.get("part"),)] = prev
            continue
        out.append(h)
        index[base + (m.get("part"),)] = h
    return out


def version_warnings(hits: list[Hit], refs: list[tuple[str, str]], period_end: date | None,
                     today: date | None = None) -> list[str]:
    """Plain-language warnings about missing or possibly outdated law text."""
    today = today or date.today()
    warnings = []
    found = {(h.meta["kind"], h.meta["section"]) for h in hits}
    for kind, num in refs:
        if (kind, num) not in found:
            word = "Section" if kind == "act" else "Rule"
            warnings.append(f"{word} {num} is not in the knowledge base. It may have been inserted "
                            f"after your indexed text was compiled. Add an updated version.")
    has_amendments = any(h.meta["kind"] in ("amendment", "notification") for h in hits)
    for h in {h.meta["doc_id"]: h for h in hits}.values():
        if h.meta["kind"] in ("amendment", "notification", "circular"):
            continue  # these are dated by enactment/issue, not "as on"
        as_on = h.meta.get("as_on")
        if not as_on:
            warnings.append(f"{h.meta['source']} has no 'as on' date, so its version can't be checked.")
            continue
        d = date.fromisoformat(as_on)
        if period_end and d < period_end:
            extra = (" Amending Acts found in the knowledge base are included below; check that "
                     "every amendment up to the period is indexed.") if has_amendments else \
                    " No amending Acts were found for it. Index the Finance Acts / Amendment Acts."
            warnings.append(f"{h.meta['source']} is as on {as_on}, before the tax period ended "
                            f"({period_end}).{extra}")
        elif (today - d).days > settings.stale_after_days:
            warnings.append(f"{h.meta['source']} is as on {as_on}. Check for amendments after that date.")
    return warnings
