"""Hybrid retrieval pieces: BM25 keyword index, Reciprocal Rank Fusion, cross-encoder reranking.

Why: vector search finds passages with the same *meaning*; it is weak on exact tokens that
matter in GST work - "DRC-06", "ASMT-10", "Rule 86B", "16(2)(aa)", "Notification 9/2023".
BM25 scores exact word overlap. Fusing both rankings (RRF) gets the best of each.
A cross-encoder then reads (question, passage) *together* and scores relevance much more
accurately than either, so it re-orders the top candidates before they reach the LLM."""
import hashlib
import math
import pickle
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from config import settings

STOP = set("""a an the of to in on for by with and or as at is are was were be been this that
these those from under any such shall may which who whom its it his her their there than then
not no into upon where when what how if also other per said""".split())


UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve "
                                      "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000,
          "crores": 10_000_000}
WORD_NUM_RE = re.compile(r"\b((?:(?:" + "|".join(list(UNITS) + list(TENS) + list(SCALES)) +
                         r")[\s-]*(?:and\s+)?)+)(?:rupees)?", re.I)


def word_numbers(text: str) -> set[float]:
    """'ten thousand rupees' -> 10000, 'twenty lakh' -> 2000000 (the Acts write amounts in words)."""
    out = set()
    for m in WORD_NUM_RE.finditer(text or ""):
        words = re.findall(r"[a-z]+", m.group(1).lower())
        if not any(w in SCALES for w in words):
            continue
        total, cur = 0, 0
        for w in words:
            if w in UNITS:
                cur += UNITS[w]
            elif w in TENS:
                cur += TENS[w]
            elif w == "hundred":
                cur = (cur or 1) * 100
            elif w in SCALES:
                total += (cur or 1) * SCALES[w]
                cur = 0
        total += cur
        if total >= 100:
            out.add(float(total))
    return out


TOKENIZER_VERSION = "2"  # change when tokenize() changes, so the saved BM25 index is rebuilt


def tokenize(text: str) -> list[str]:
    """Lower-case words; keeps form and section tokens whole AND as parts:
    'DRC-06' -> drc-06, drc, 06 ; '16(2)(aa)' -> 16(2)(aa), 16
    Amounts match however they are written: '10,000' -> 10000 and 'ten thousand rupees' -> 10000
    (the Acts write amounts in words, notices and questions in figures)."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    out = [str(int(v)) for v in word_numbers(text)]
    for tok in re.findall(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*(?:\(\w{1,4}\))*", text):
        if tok in STOP:
            continue
        out.append(tok)
        parts = re.findall(r"[a-z0-9]+", tok)
        if len(parts) > 1:
            out.extend(p for p in parts if p not in STOP)
    return out


def _match(meta: dict, where: dict | None) -> bool:
    """Evaluate the subset of Chroma 'where' filters used in this project."""
    if not where:
        return True
    if "$and" in where:
        return all(_match(meta, w) for w in where["$and"])
    if "$or" in where:
        return any(_match(meta, w) for w in where["$or"])
    for key, cond in where.items():
        val = meta.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$ne" in cond and val == cond["$ne"]:
                return False
            if "$eq" in cond and val != cond["$eq"]:
                return False
        elif val != cond:
            return False
    return True


class BM25Index:
    """Okapi BM25 over every passage in the knowledge base (k1=1.5, b=0.75)."""

    def __init__(self, ids, docs, metas, k1: float = 1.5, b: float = 0.75):
        self.ids, self.docs, self.metas = ids, docs, metas
        self.k1, self.b = k1, b
        self.tf = []
        df = Counter()
        self.lens = []
        for d in docs:
            c = Counter(tokenize(d))
            self.tf.append(c)
            self.lens.append(sum(c.values()))
            df.update(c.keys())
        n = len(docs)
        self.avg = (sum(self.lens) / n) if n else 1
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings = defaultdict(list)
        for i, c in enumerate(self.tf):
            for t in c:
                self.postings[t].append(i)

    def search(self, query: str, k: int = 10, where: dict | None = None) -> list[tuple[int, float]]:
        q = [t for t in tokenize(query) if t in self.idf]
        scores = defaultdict(float)
        for t in set(q):
            idf = self.idf[t]
            for i in self.postings[t]:
                f = self.tf[i][t]
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for i, s in ranked:
            if _match(self.metas[i], where):
                out.append((i, s))
                if len(out) >= k:
                    break
        return out


def load_bm25(collection) -> BM25Index:
    """Build (or load from data/bm25.pkl) the BM25 index; rebuilt automatically whenever
    documents are added or removed."""
    got = collection.get(include=["documents", "metadatas"])
    sig = hashlib.sha1((TOKENIZER_VERSION + "|" + "|".join(sorted(got["ids"]))).encode()).hexdigest()
    path = Path(settings.data_dir) / "bm25.pkl"
    try:
        with open(path, "rb") as f:
            saved_sig, index = pickle.load(f)
        if saved_sig == sig:
            return index
    except Exception:
        pass
    index = BM25Index(got["ids"], got["documents"], got["metadatas"])
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((sig, index), f)
    except Exception as e:
        print(f"[bm25] could not cache index: {e}")
    return index


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1.0 / (k + rank)
    return scores


@lru_cache(maxsize=1)
def _cross_encoder(name: str):
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name, max_length=512)
    except Exception as e:
        print(f"[rerank] could not load {name}: {e}. Reranking is switched off.")
        return None


def rerank(query: str, hits: list, top_n: int | None = None) -> list:
    """Re-order passages by a cross-encoder relevance score (stored in hit.score)."""
    if not hits or not settings.rerank:
        return hits
    model = _cross_encoder(settings.rerank_model)
    if model is None:
        return hits
    # the passage header (law, section, title) helps the cross-encoder; keep it
    scores = model.predict([(query, h.text[:1500]) for h in hits], batch_size=16, show_progress_bar=False)
    for h, s in zip(hits, scores):
        h.score = float(s)
    out = sorted(hits, key=lambda h: -h.score)
    return out[:top_n] if top_n else out
