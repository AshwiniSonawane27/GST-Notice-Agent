"""Long-term memory of the agent (stored on this PC in the same ChromaDB as the law).

Three kinds of memory:
- case     (episodic)  an allegation and the position a CA APPROVED for it. Similar future
                       allegations get these as "past cases" for consistency.
- lesson   (reflexion) a mistake the judge caught and how it was fixed. Recalled for similar
                       tasks so the model does not repeat it.
- qa       (examples)  a question with a CA-approved answer. Recalled as worked examples
                       (the same idea DSPy's few-shot bootstrapping automates).
Only CA-approved items become cases / examples, so the memory never learns from unchecked
AI output. Everything can be exported as training data (evals.py export-training)."""
import json
import uuid
from datetime import datetime

from config import settings


class Memory:
    def __init__(self, kb):
        self.col = kb.client.get_or_create_collection(
            "agent_memory", embedding_function=kb.ef, metadata={"hnsw:space": "cosine"})

    # ------------------------------------------------------------ write
    def _add(self, kind: str, text: str, payload: dict, **meta) -> str:
        mid = f"{kind}:{uuid.uuid4().hex[:10]}"
        self.col.add(ids=[mid], documents=[text], metadatas=[{
            "kind": kind, "created": datetime.now().isoformat(timespec="seconds"),
            "payload": json.dumps(payload, ensure_ascii=False, default=str)[:20000],
            **{k: str(v)[:200] for k, v in meta.items()}}])
        return mid

    @staticmethod
    def allegation_text(allegation: dict) -> str:
        return (f"{allegation.get('category', '')}: {allegation.get('issue', '')} "
                f"Sections: {allegation.get('sections_cited', '')}")

    def save_case(self, notice: dict, allegation: dict, position: dict, approved_by: str = "CA",
                  note: str = "") -> str:
        return self._add("case", self.allegation_text(allegation),
                         {"notice_type": notice.get("notice_type"), "allegation": allegation,
                          "position": position, "note": note},
                         category=allegation.get("category", ""), approved_by=approved_by)

    def save_lesson(self, task: str, issues: list[str], fix_summary: str = "") -> str:
        text = f"{task[:300]}\nProblems found: {'; '.join(issues)[:600]}"
        return self._add("lesson", text, {"task": task[:1000], "issues": issues, "fix": fix_summary})

    def save_qa(self, question: str, answer: str, approved_by: str = "CA") -> str:
        return self._add("qa", question, {"question": question, "answer": answer}, approved_by=approved_by)

    # ------------------------------------------------------------ read
    def recall(self, kind: str, query: str, k: int = 2, min_similarity: float = 0.7) -> list[dict]:
        if not settings.use_memory or self.col.count() == 0:
            return []
        try:
            res = self.col.query(query_texts=[query], n_results=k, where={"kind": kind})
        except Exception:
            return []
        out = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            if 1 - dist >= min_similarity:
                out.append({"text": doc, "similarity": round(1 - dist, 3), **json.loads(meta["payload"])})
        return out

    def past_cases_text(self, allegation: dict, k: int = 2) -> str:
        cases = self.recall("case", self.allegation_text(allegation), k)
        if not cases:
            return ""
        lines = []
        for c in cases:
            p = c.get("position", {})
            lines.append(f"- Similar allegation: {c['allegation'].get('issue', '')[:300]}\n"
                         f"  CA-approved position: {p.get('position')} (accepted {p.get('tax_accepted')}, "
                         f"contested {p.get('tax_contested')}). Reason: {str(p.get('reasoning', ''))[:400]}")
        return "\n".join(lines)

    def lessons_text(self, task: str, k: int = 2) -> str:
        lessons = self.recall("lesson", task, k, min_similarity=0.75)
        return "\n".join(f"- Avoid: {'; '.join(x.get('issues', []))[:300]}" for x in lessons)

    def examples_text(self, question: str, k: int = 2) -> str:
        qa = self.recall("qa", question, k, min_similarity=0.75)
        return "\n\n".join(f"Q: {x['question']}\nA (CA-approved): {x['answer'][:1200]}" for x in qa)

    def all(self, kind: str | None = None) -> list[dict]:
        got = self.col.get(where={"kind": kind} if kind else None, include=["documents", "metadatas"])
        return [{"id": i, "text": d, **m, "payload": json.loads(m["payload"])}
                for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
