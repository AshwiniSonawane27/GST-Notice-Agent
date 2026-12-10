"""The agent's workflows as graphs (LangGraph), with a plain-Python fallback.

NOTICE WORKFLOW
    extract ─► retrieve ─► decide ─► check ──(problems & revisions left)──► decide   (Reflexion)
                  ▲                    │
                  └──(next allegation)─┤
                                       └──(all done)──► draft ─► check_draft ─┬─► draft (revise)
                                                                              └─► END
QUESTION WORKFLOW
    plan ─► retrieve ─► answer ─► check ──(problems & revisions left)──► answer (revise)
                                    └──► END

check = deterministic SIGNALS (judge.py) always, plus the LLM JUDGE depending on AGENT_MODE:
    fast      signals only, no revision
    balanced  judge + one revision only when the signals find a problem   (default)
    thorough  query planning + judge on every output + revision when the judge says so

Why a graph instead of a free ReAct loop: a GST reply must always cover the same steps in the
same order. A fixed graph with bounded loops is predictable and auditable; a free ReAct agent
on a 7B model tends to skip steps or loop. The model still reasons (analysis field), plans
searches, and critiques/revises - inside guard rails.

With LangGraph installed (pip install langgraph) every step is checkpointed: the state after
each node is saved under the run's trace id. With langgraph-checkpoint-sqlite installed the
checkpoints go to data/checkpoints.sqlite and an interrupted analysis can be resumed with
resume_notice(agent, trace_id). Without LangGraph the same nodes run in a simple loop."""
from pathlib import Path
from typing import Any, Callable, TypedDict

from config import settings
from judge import answer_signals, draft_signals, llm_judge, position_signals
from rag import Hit
from tracing import add_signals, span, trace

END = "__end__"


# ---------------------------------------------------------------- helpers
def _hits_to_state(hits: list[Hit]) -> list[dict]:
    return [{"text": h.text, "meta": h.meta, "score": h.score} for h in hits]


def _hits_from_state(items: list[dict]) -> list[Hit]:
    return [Hit(i["text"], i["meta"], i.get("score", 0.0)) for i in items]


def _mode() -> str:
    return settings.agent_mode if settings.agent_mode in ("fast", "balanced", "thorough") else "balanced"


def _needs_judge(signals_ok: bool) -> bool:
    mode = _mode()
    return mode == "thorough" or (mode == "balanced" and not signals_ok)


def _checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3
        path = Path(settings.data_dir) / "checkpoints.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
    except Exception:
        from langgraph.checkpoint.memory import InMemorySaver
        return InMemorySaver()


def _run(nodes: dict[str, Callable], routes: dict[str, Callable], entry: str, state: dict,
         thread_id: str, schema) -> dict:
    """Run with LangGraph if available, else with the built-in loop. Same nodes, same routes."""
    if settings.use_langgraph:
        try:
            from langgraph.graph import StateGraph
        except ImportError:
            StateGraph = None
        if StateGraph is not None:
            g = StateGraph(schema)
            for name, fn in nodes.items():
                g.add_node(name, fn)
            g.set_entry_point(entry)
            for name in nodes:
                if name in routes:
                    g.add_conditional_edges(name, routes[name])
            app = g.compile(checkpointer=_checkpointer())
            return app.invoke(state, config={"configurable": {"thread_id": thread_id},
                                             "recursion_limit": 300})
    node = entry
    steps = 0
    while node != END:
        state.update(nodes[node](state) or {})
        node = routes[node](state)
        steps += 1
        if steps > 300:
            raise RuntimeError("Workflow did not finish (too many steps).")
    return state


# ================================================================ NOTICE WORKFLOW
class NoticeState(TypedDict, total=False):
    data: bytes
    mime: str
    recon_text: str
    notice: dict
    i: int
    current: dict
    results: list
    draft: str
    draft_feedback: list
    draft_revisions: int
    draft_quality: dict


def build_notice_nodes(agent, progress: Callable[[str], None], recon: dict | None = None):
    """recon (with pandas tables) stays outside the graph state; the state holds its text form,
    so every checkpoint can be saved."""
    from agent import AllegationResult
    from reconcile import recon_as_text

    def extract(s):
        progress("Reading the notice and extracting allegations")
        notice = agent.extract_notice(s["data"], s["mime"])
        return {"notice": notice, "recon_text": recon_as_text(recon or {}),
                "i": 0, "results": [], "draft_revisions": 0, "data": b""}  # drop the file bytes

    def retrieve(s):
        a = s["notice"]["allegations"][s["i"]]
        progress(f"{a.get('id')}: finding the law")
        hits, warnings = agent.retrieve_law(s["notice"], a)
        return {"current": {"allegation": a, "hits": _hits_to_state(hits), "warnings": warnings,
                            "position": {}, "revisions": 0, "feedback": [], "quality": {}}}

    def decide(s):
        c = dict(s["current"])
        a = c["allegation"]
        progress(f"{a.get('id')}: deciding a position" + (" (revising)" if c["feedback"] else ""))
        res = AllegationResult(a, _hits_from_state(c["hits"]), c["warnings"])
        c["position"] = agent.decide_position(s["notice"], res, s["recon_text"],
                                              feedback=c["feedback"] or None,
                                              previous=c["position"] or None)
        return {"current": c}

    def check(s):
        c = dict(s["current"])
        a = c["allegation"]
        hits = _hits_from_state(c["hits"])
        context = f"{s['notice']}\n{s['recon_text']}\n" + " ".join(h.text for h in hits)
        with span("check_position", allegation=a.get("id")) as sp:
            sig = position_signals(c["position"], a, hits, context)
            judged = {}
            if _needs_judge(sig["ok"]):
                progress(f"{a.get('id')}: reviewing the position")
                from agent import format_sources
                judged = llm_judge(agent.judge, f"Decide a position on this allegation: {a}",
                                   str(c["position"]), format_sources(hits[:agent.max_sources],
                                                                      agent.chunk_chars // 2),
                                   context=s["recon_text"])
            sp["output"] = {"signals": sig["issues"], "judge": judged.get("score"),
                            "verdict": judged.get("verdict")}
        problems = sig["issues"] + (judged.get("issues", []) if judged.get("verdict") == "revise" else [])
        c["quality"] = {"signals": sig, "judge": judged, "revisions": c["revisions"]}
        can_revise = _mode() != "fast" and c["revisions"] < settings.max_revisions
        if problems and can_revise:
            c["feedback"] = problems
            c["revisions"] += 1
            c["quality"]["pending_revision"] = True
            return {"current": c}
        if c["revisions"] and not problems and c["feedback"]:
            # Reflexion: remember what went wrong so similar tasks avoid it next time
            agent.memory.save_lesson(f"position {a.get('category')} {a.get('issue')}", c["feedback"])
        c["quality"]["pending_revision"] = False
        if problems:
            c["warnings"] = c["warnings"] + [f"Quality check: {p}" for p in problems]
        results = list(s["results"]) + [c]
        return {"current": c, "results": results, "i": s["i"] + 1}

    def draft(s):
        progress("Drafting the reply" + (" (revising)" if s.get("draft_feedback") else ""))
        results = [AllegationResult(r["allegation"], _hits_from_state(r["hits"]), r["warnings"], r["position"])
                   for r in s["results"]]
        text = agent.draft_reply(s["notice"], results, s["recon_text"],
                                 feedback=s.get("draft_feedback") or None, previous=s.get("draft", ""),
                                 recon=recon or {})
        return {"draft": text}

    def check_draft(s):
        hits = [h for r in s["results"] for h in _hits_from_state(r["hits"])]
        from reply import totals
        results = [AllegationResult(r["allegation"], [], r["warnings"], r["position"]) for r in s["results"]]
        context = (f"{s['notice']}\n{s['recon_text']}\nTOTALS: {totals(results)}\n" +
                   " ".join(str(r["position"]) for r in s["results"]))
        with span("check_draft") as sp:
            sig = draft_signals(s["draft"], hits, context)
            judged = {}
            if _mode() == "thorough":
                progress("Reviewing the draft")
                judged = llm_judge(agent.judge, "Draft a formal reply to this GST notice.", s["draft"][:8000],
                                   "\n".join(h.label for h in hits[:20]), context=context)
            sp["output"] = {"signals": sig["issues"], "judge": judged.get("score")}
        problems = sig["issues"] + (judged.get("issues", []) if judged.get("verdict") == "revise" else [])
        revs = s.get("draft_revisions", 0)
        if problems and _mode() != "fast" and revs < settings.max_revisions:
            return {"draft_feedback": problems, "draft_revisions": revs + 1,
                    "draft_quality": {"signals": sig, "judge": judged, "pending_revision": True}}
        return {"draft_feedback": [], "draft_quality": {"signals": sig, "judge": judged, "revisions": revs,
                                                        "remaining_issues": problems}}

    nodes = {"extract": extract, "retrieve": retrieve, "decide": decide, "check": check,
             "draft": draft, "check_draft": check_draft}

    def after_extract(s):
        return "retrieve" if s["notice"].get("allegations") else "draft"

    def after_check(s):
        if s["current"]["quality"].get("pending_revision"):
            return "decide"
        return "retrieve" if s["i"] < len(s["notice"].get("allegations", [])) else "draft"

    def after_check_draft(s):
        return "draft" if s["draft_quality"].get("pending_revision") else END

    routes = {"extract": after_extract, "retrieve": lambda s: "decide", "decide": lambda s: "check",
              "check": after_check, "draft": lambda s: "check_draft", "check_draft": after_check_draft}
    return nodes, routes


def run_notice(agent, data: bytes, mime: str, recon: dict,
               progress: Callable[[str], None] = lambda s: None) -> dict:
    from agent import AllegationResult
    with trace("analyse_notice", mime=mime, mode=_mode(), llm=f"{agent.llm.name}:{agent.llm.model}") as (t, _):
        nodes, routes = build_notice_nodes(agent, progress, recon)
        state = _run(nodes, routes, "extract", {"data": data, "mime": mime}, t.id, NoticeState)
        results = []
        for r in state.get("results", []):
            ar = AllegationResult(r["allegation"], _hits_from_state(r["hits"]), r["warnings"], r["position"])
            ar.quality = r.get("quality", {})
            results.append(ar)
        notice = dict(state["notice"])
        dq = state.get("draft_quality", {})
        if dq.get("remaining_issues"):
            notice["notes"] = (str(notice.get("notes") or "") + " | Draft check: " +
                               "; ".join(dq["remaining_issues"])).strip(" |")
        add_signals(
            allegations=len(results),
            positions_passing_checks=sum(1 for r in results if r.quality.get("signals", {}).get("ok")),
            revisions=sum(r.quality.get("revisions", 0) for r in results) + dq.get("revisions", 0),
            judge_scores=[r.quality.get("judge", {}).get("score") for r in results],
            draft_issues=dq.get("remaining_issues", []))
        progress("done")
        return {"notice": notice, "results": results, "recon": recon, "draft": state.get("draft", ""),
                "trace_id": t.id}


def resume_notice(agent, trace_id: str, progress: Callable[[str], None] = print) -> dict | None:
    """Continue an interrupted analysis from its last checkpoint (needs LangGraph with
    langgraph-checkpoint-sqlite). Returns the final state, or None if nothing to resume."""
    from langgraph.graph import StateGraph
    nodes, routes = build_notice_nodes(agent, progress)
    g = StateGraph(NoticeState)
    for name, fn in nodes.items():
        g.add_node(name, fn)
    g.set_entry_point("extract")
    for name in nodes:
        g.add_conditional_edges(name, routes[name])
    app = g.compile(checkpointer=_checkpointer())
    cfg = {"configurable": {"thread_id": trace_id}, "recursion_limit": 300}
    if not app.get_state(cfg).next:
        return None
    return app.invoke(None, config=cfg)


# ================================================================ QUESTION WORKFLOW
class QuestionState(TypedDict, total=False):
    question: str
    history: list
    notice: Any
    plan: dict
    hits: list
    warnings: list
    reply: str
    feedback: list
    revisions: int
    quality: dict


def build_question_nodes(agent):
    def plan(s):
        if _mode() != "thorough":
            return {"plan": {}, "revisions": 0}
        return {"plan": agent.plan_queries(s["question"]), "revisions": 0}

    def retrieve(s):
        hits, warnings = agent.retrieve_for_question(s["question"], s.get("notice"), s.get("plan"))
        return {"hits": _hits_to_state(hits), "warnings": warnings}

    def answer(s):
        reply = agent.compose_answer(s["question"], s.get("history") or [], s.get("notice"),
                                     _hits_from_state(s["hits"]), s.get("warnings") or [],
                                     feedback=s.get("feedback") or None, previous=s.get("reply", ""))
        return {"reply": reply}

    def check(s):
        from agent import format_sources
        hits = _hits_from_state(s["hits"])[:agent.max_sources]
        with span("check_answer") as sp:
            sig = answer_signals(s["reply"], hits, str(s.get("notice") or ""))
            judged = {}
            if _needs_judge(sig["ok"]):
                judged = llm_judge(agent.judge, f"Answer this question: {s['question']}", s["reply"],
                                   format_sources(hits, agent.chunk_chars // 2))
            sp["output"] = {"signals": sig["issues"], "judge": judged.get("score"),
                            "verdict": judged.get("verdict")}
        problems = sig["issues"] + (judged.get("issues", []) if judged.get("verdict") == "revise" else [])
        revs = s.get("revisions", 0)
        if problems and _mode() != "fast" and revs < settings.max_revisions:
            return {"feedback": problems, "revisions": revs + 1,
                    "quality": {"signals": sig, "judge": judged, "pending_revision": True}}
        if revs and not problems and s.get("feedback"):
            agent.memory.save_lesson(f"answer: {s['question']}", s["feedback"])
        return {"feedback": [], "quality": {"signals": sig, "judge": judged, "revisions": revs,
                                            "remaining_issues": problems}}

    nodes = {"plan": plan, "retrieve": retrieve, "answer": answer, "check": check}
    routes = {"plan": lambda s: "retrieve", "retrieve": lambda s: "answer", "answer": lambda s: "check",
              "check": lambda s: "answer" if s["quality"].get("pending_revision") else END}
    return nodes, routes


def run_question(agent, question: str, history: list[dict], notice: dict | None = None) -> dict:
    with trace("answer_question", question=question, mode=_mode(),
               llm=f"{agent.llm.name}:{agent.llm.model}") as (t, _):
        nodes, routes = build_question_nodes(agent)
        state = _run(nodes, routes, "plan", {"question": question, "history": history, "notice": notice},
                     t.id, QuestionState)
        q = state.get("quality", {})
        sig, judged = q.get("signals", {}), q.get("judge", {})
        parts = [f"Checks: {'passed' if not q.get('remaining_issues') else 'issues found'}"]
        if judged.get("score"):
            parts.append(f"judge score {judged['score']}/5")
        if q.get("revisions"):
            parts.append(f"revised {q['revisions']}x")
        if q.get("remaining_issues"):
            parts.append("; ".join(q["remaining_issues"])[:300])
        line = " · ".join(parts)
        add_signals(checks_ok=not q.get("remaining_issues"), judge_score=judged.get("score"),
                    revisions=q.get("revisions", 0), citations=sig.get("citations"),
                    issues=q.get("remaining_issues", []))
        return {"reply": state["reply"], "hits": _hits_from_state(state["hits"]), "quality": q,
                "quality_line": line, "trace_id": t.id}
