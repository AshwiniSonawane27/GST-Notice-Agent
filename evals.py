"""Evaluation suite: measure accuracy and speed, compare configurations, calibrate the judge.

    python evals.py retrieval                 # no LLM: is the right section retrieved? (hit@k, MRR)
    python evals.py questions [--judge]       # full answers: facts correct? cited? latency
    python evals.py notice [--scan]           # Shubh sample notice vs expected results
    python evals.py notice --spec evals/notice_sai_agro.json   # the Sai Agro DRC-01A case
    python evals.py report [--days 7]         # latency/throughput summary from the traces
    python evals.py calibrate labels.csv      # LLM judge agreement with CA scores
    python evals.py export-training           # CA-approved memory -> fine-tuning data (JSONL)
Add --profile to questions/notice to profile the Python side with cProfile.
Add --tag NAME to label a run (e.g. --tag hybrid_rerank) so runs can be compared.
Results go to data/evals/: a CSV per run and a line appended to data/evals/history.csv."""
import argparse
import cProfile
import csv
import json
import os
import pstats
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from config import settings

OUT = Path(settings.data_dir) / "evals"


def _pct(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = (len(values) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[f] + (values[c] - values[f]) * (k - f), 3)


def _load_questions(path="evals/questions.jsonl"):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _config_label() -> dict:
    return {"provider": settings.provider,
            "model": {"ollama": settings.ollama_model, "openai": settings.openai_model}.get(settings.provider,
                                                                                          settings.model),
            "hybrid": settings.hybrid_search, "rerank": settings.rerank and settings.rerank_model,
            "mode": settings.agent_mode}


def _save(name: str, rows: list[dict], summary: dict, tag: str):
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUT / f"{stamp}_{name}{'_' + tag if tag else ''}.csv"
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    hist = OUT / "history.csv"
    line = {"time": stamp, "eval": name, "tag": tag, **_config_label(), **summary}
    new = not hist.exists()
    with open(hist, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(line))
        if new:
            w.writeheader()
        w.writerow(line)
    print(f"\nDetails: {path}\nHistory: {hist}")


def _kb():
    from rag import KnowledgeBase
    return KnowledgeBase()


def _agent():
    from agent import NoticeAgent
    from llm import make_llm
    return NoticeAgent(make_llm(), _kb())


# ---------------------------------------------------------------- retrieval (no LLM)
def eval_retrieval(args):
    from rag import parse_refs
    kb = _kb()
    rows, ranks = [], []
    t0 = time.perf_counter()
    for q in _load_questions():
        if q["out_of_scope"]:
            continue
        t = time.perf_counter()
        # test the hard case too: the question WITHOUT its section number
        variants = [("with_ref", q["question"]),
                    ("no_ref", re.sub(r"\s*(under|as per|in)\s+(section|rule)\s+\S+", "", q["question"],
                                      flags=re.I))]
        for variant, text in variants:
            hits = kb.retrieve_for(text, parse_refs(text), None, k=6)
            rank = next((i for i, h in enumerate(hits, 1)
                         if h.meta.get("section") == q["expect_section"] and h.meta.get("law") == "CGST"
                         and h.meta.get("kind") in (q["expect_kind"], "commentary")), None)
            ranks.append((variant, rank))
            rows.append({"id": q["id"], "variant": variant, "question": text, "rank": rank,
                         "top3": " || ".join(h.label[:70] for h in hits[:3]),
                         "seconds": round(time.perf_counter() - t, 3)})
    summary = {}
    for variant in ("with_ref", "no_ref"):
        r = [x for v, x in ranks if v == variant]
        summary[f"{variant}_hit@3"] = round(sum(1 for x in r if x and x <= 3) / len(r), 3)
        summary[f"{variant}_hit@8"] = round(sum(1 for x in r if x and x <= 8) / len(r), 3)
        summary[f"{variant}_mrr"] = round(sum(1 / x for x in r if x) / len(r), 3)
    summary["avg_seconds"] = round((time.perf_counter() - t0) / max(len(rows), 1), 3)
    print("\nRETRIEVAL", json.dumps(summary, indent=1))
    _save("retrieval", rows, summary, args.tag)


# ---------------------------------------------------------------- questions (full answers)
def eval_questions(args):
    from judge import llm_judge
    from tracing import load_traces
    agent = _agent()
    rows = []
    consecutive_errors = 0
    for q in _load_questions():
        if args.only and q["id"] not in args.only.split(","):
            continue
        t = time.perf_counter()
        try:
            reply, hits = agent.answer(q["question"], [], None)
            err = ""
        except Exception as e:
            reply, hits, err = "", [], f"{type(e).__name__}: {e}"
        secs = time.perf_counter() - t
        facts = [bool(re.search(f, reply, re.I | re.S)) for f in q["facts"]]
        rank = None
        if q["expect_section"]:
            rank = next((i for i, h in enumerate(hits, 1) if h.meta.get("section") == q["expect_section"]
                         and h.meta.get("law") == "CGST"), None)
        row = {"id": q["id"], "question": q["question"], "fact_recall": round(sum(facts) / len(facts), 2),
               "all_facts": all(facts), "source_rank": rank, "expects_source": bool(q["expect_section"]),
               "seconds": round(secs, 1),
               "quality": agent.last_quality, "error": err, "answer": reply[:1500]}
        if args.judge and reply and not err:
            from agent import format_sources
            j = llm_judge(agent.judge, q["question"], reply, format_sources(hits[:8], 700))
            row["judge_score"] = j.get("score")
            row["judge_issues"] = "; ".join(j.get("issues", []))
        rows.append(row)
        print(f"{q['id']} facts {row['fact_recall']:.0%} rank {rank} {secs:5.1f}s  {q['question'][:60]}")
        if err:
            print(f"      ERROR: {err[:200]}")
            consecutive_errors += 1
            if consecutive_errors >= 3:
                print("\nSTOPPED: 3 questions in a row failed. The model server is not reachable "
                      "(Kaggle session or tunnel stopped?). Fix it, then re-run.")
                break
        else:
            consecutive_errors = 0
    traces = [t for t in load_traces(1) if t["name"] == "answer_question"][-len(rows):]
    llm = [s for t in traces for s in t["spans"] if s.get("type") == "llm"]
    good = [r for r in rows if not r["error"]]  # questions that failed with an error are not scored
    summary = {
        "questions": len(rows),
        "errors": len(rows) - len(good),
        "accuracy_all_facts": round(sum(r["all_facts"] for r in good) / max(len(good), 1), 3),
        "fact_recall": round(statistics.mean(r["fact_recall"] for r in good), 3) if good else 0,
        "source_found": round(sum(1 for r in good if r["source_rank"]) /
                              max(sum(1 for r in good if r["expects_source"]), 1), 3),
        "p50_seconds": _pct([r["seconds"] for r in good], 50), "p95_seconds": _pct([r["seconds"] for r in good], 95),
        "ttft_p50": _pct([s.get("ttft_s") for s in llm], 50), "tokens_per_s_p50": _pct([s.get("tokens_per_s") for s in llm], 50),
    }
    if args.judge:
        sc = [r.get("judge_score") for r in rows if r.get("judge_score")]
        summary["judge_avg"] = round(statistics.mean(sc), 2) if sc else None
    print("\nQUESTIONS", json.dumps(summary, indent=1))
    _save("questions", rows, summary, args.tag)


# ---------------------------------------------------------------- notice (end to end)
def eval_notice(args):
    from reconcile import FileDataSource, build_reconciliation, load_table
    spec = json.load(open(args.spec, encoding="utf-8"))
    exp = spec["expect"]
    agent = _agent()
    rd = lambda k: load_table(open(spec[k], "rb").read(), spec[k])  # noqa: E731
    recon = build_reconciliation(FileDataSource(rd("returns_summary"), rd("purchase_register"), rd("gstr2b")))
    path = spec["scan"] if args.scan else spec["notice"]
    mime = "image/jpeg" if path.endswith(".jpg") else "application/pdf"
    t = time.perf_counter()
    out = agent.analyse(open(path, "rb").read(), mime, recon, progress=lambda m: print("  >", m))
    secs = time.perf_counter() - t
    n = out["notice"]
    amounts = sorted(float(a.get("tax_amount") or 0) for a in n.get("allegations", []))
    acc = sum(float(r.position.get("tax_accepted") or 0) for r in out["results"])
    con = sum(float(r.position.get("tax_contested") or 0) for r in out["results"])
    tol = exp["tolerance"]
    checks = {
        "notice_type": n.get("notice_type") == exp["notice_type"],
        "gstin": (n.get("gstin") or "").replace(" ", "") == exp["gstin"],
        "period": n.get("tax_period_from") == exp["tax_period_from"] and n.get("tax_period_to") == exp["tax_period_to"],
        "reply_due": n.get("reply_due_date") == exp["reply_due_date"],
        "allegation_count": len(n.get("allegations", [])) == exp["allegations"],
        "amounts": all(any(abs(a - x) < 1 for a in amounts) for x in exp["allegation_amounts"]),
        "accepted_total": abs(acc - exp["accepted_total_approx"]) <= tol * exp["accepted_total_approx"],
        "contested_total": abs(con - exp["contested_total_approx"]) <= tol * exp["contested_total_approx"],
        "positions_pass_checks": all(r.quality.get("signals", {}).get("ok") for r in out["results"]),
    }
    for word in exp["draft_must_contain"]:
        checks[f"draft_has_{word}"] = word.lower().replace("-", "") in out["draft"].lower().replace("-", "")
    rows = [{"check": k, "pass": v} for k, v in checks.items()]
    for r in rows:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['check']}")
    summary = {"input": "scan" if args.scan else "pdf", "checks_passed": f"{sum(checks.values())}/{len(checks)}",
               "score": round(sum(checks.values()) / len(checks), 3), "seconds": round(secs, 1),
               "accepted": acc, "contested": con, "trace_id": out.get("trace_id")}
    print("\nNOTICE", json.dumps(summary, indent=1))
    _save("notice", rows, summary, args.tag)


# ---------------------------------------------------------------- report from traces
def eval_report(args):
    from tracing import load_traces
    traces = load_traces(args.days)
    if not traces:
        print("No traces yet. Use the app or run an eval first.")
        return
    print(f"\n{len(traces)} requests in the last {args.days} day(s)\n")
    print(f"{'request':<18}{'count':>6}{'p50 s':>9}{'p95 s':>9}{'errors':>8}")
    for name in sorted({t['name'] for t in traces}):
        ts = [t for t in traces if t["name"] == name]
        errs = sum(1 for t in ts if any(s.get("status") == "error" for s in t["spans"]))
        print(f"{name:<18}{len(ts):>6}{_pct([t['duration_s'] for t in ts], 50):>9}"
              f"{_pct([t['duration_s'] for t in ts], 95):>9}{errs:>8}")
    llm = [s for t in traces for s in t["spans"] if s.get("type") == "llm" and s.get("status") == "ok"]
    if llm:
        print(f"\nLLM calls: {len(llm)}")
        for label, key in [("Time to first token (s)", "ttft_s"), ("Inter-token latency (ms)", "itl_ms"),
                           ("End-to-end per call (s)", "e2e_s"), ("Generation speed (tokens/s)", "tokens_per_s"),
                           ("Prompt tokens", "prompt_tokens"), ("Output tokens", "completion_tokens"),
                           ("Prompt processing (s)", "prompt_eval_s"), ("Model load (s)", "load_s")]:
            vals = [s.get(key) for s in llm]
            if any(v is not None for v in vals):
                print(f"  {label:<30} p50 {_pct(vals, 50)!s:>9}   p95 {_pct(vals, 95)!s:>9}")
    steps = {}
    for t in traces:
        for s in t["spans"]:
            if s.get("type") == "step":
                steps.setdefault(s["name"], []).append(s.get("duration_s") or 0)
    print("\nTime per step (where the time goes):")
    for name, vals in sorted(steps.items(), key=lambda x: -sum(x[1])):
        print(f"  {name:<22} total {sum(vals):8.1f}s   p50 {_pct(vals, 50)!s:>7}s   n={len(vals)}")
    sig = [t["signals"] for t in traces if t.get("signals")]
    if sig:
        judged = [s.get("judge_score") for s in sig if isinstance(s.get("judge_score"), (int, float))]
        print(f"\nQuality: {sum(1 for s in sig if s.get('checks_ok'))}/{len(sig)} answers passed checks"
              + (f", judge average {statistics.mean(judged):.2f}/5" if judged else ""))


# ---------------------------------------------------------------- judge calibration
def eval_calibrate(args):
    """labels.csv columns: question, answer, ca_score (1-5) [, sources]. The judge scores each
    answer; we report how often it agrees with the CA. Tune RUBRIC in judge.py or JUDGE_MODEL
    until agreement is high (kappa > 0.6 is good)."""
    from judge import llm_judge
    agent = _agent()
    rows = list(csv.DictReader(open(args.labels, encoding="utf-8")))
    out = []
    for r in rows:
        sources = r.get("sources") or ""
        if not sources:
            hits, _ = agent.retrieve_for_question(r["question"], None)
            from agent import format_sources
            sources = format_sources(hits[:8], 700)
        j = llm_judge(agent.judge, r["question"], r["answer"], sources)
        ca = float(r["ca_score"])
        out.append({"question": r["question"][:80], "ca_score": ca, "judge_score": j.get("score"),
                    "ca_pass": ca >= 4, "judge_pass": j.get("verdict") == "pass",
                    "issues": "; ".join(j.get("issues", []))})
        print(f"CA {ca}  judge {j.get('score')}  {r['question'][:60]}")
    n = len(out)
    agree = sum(o["ca_pass"] == o["judge_pass"] for o in out) / n
    p_yes = (sum(o["ca_pass"] for o in out) / n) * (sum(o["judge_pass"] for o in out) / n)
    p_no = (1 - sum(o["ca_pass"] for o in out) / n) * (1 - sum(o["judge_pass"] for o in out) / n)
    kappa = (agree - (p_yes + p_no)) / (1 - (p_yes + p_no)) if (p_yes + p_no) < 1 else 1.0
    mae = statistics.mean(abs(o["ca_score"] - (o["judge_score"] or 3)) for o in out)
    summary = {"items": n, "pass_fail_agreement": round(agree, 3), "cohen_kappa": round(kappa, 3),
               "mean_abs_error": round(mae, 2)}
    print("\nCALIBRATION", json.dumps(summary, indent=1))
    _save("calibration", out, summary, args.tag)


# ---------------------------------------------------------------- training data export
def eval_export(args):
    """CA-approved cases and answers -> chat-format JSONL for supervised fine-tuning (SFT),
    e.g. LoRA with Unsloth on a Kaggle GPU. DPO pairs are written when the CA corrected the
    model (the original model output is stored with the approved one)."""
    from agent import GROUNDING
    from memory import Memory
    mem = Memory(_kb())
    folder = Path(settings.data_dir) / "training"
    folder.mkdir(parents=True, exist_ok=True)
    sft, dpo = [], []
    for item in mem.all("qa"):
        p = item["payload"]
        sft.append({"messages": [{"role": "system", "content": GROUNDING},
                                 {"role": "user", "content": p["question"]},
                                 {"role": "assistant", "content": p["answer"]}]})
        if p.get("model_answer") and p["model_answer"] != p["answer"]:
            dpo.append({"prompt": p["question"], "chosen": p["answer"], "rejected": p["model_answer"]})
    for item in mem.all("case"):
        p = item["payload"]
        sft.append({"messages": [{"role": "system", "content": GROUNDING},
                                 {"role": "user", "content": f"Decide a position on: {json.dumps(p['allegation'])}"},
                                 {"role": "assistant", "content": json.dumps(p["position"])}]})
        if p.get("model_position") and p["model_position"] != p["position"]:
            dpo.append({"prompt": json.dumps(p["allegation"]), "chosen": json.dumps(p["position"]),
                        "rejected": json.dumps(p["model_position"])})
    for name, data in (("sft.jsonl", sft), ("dpo.jsonl", dpo)):
        with open(folder / name, "w", encoding="utf-8") as f:
            for d in data:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"SFT examples: {len(sft)}  DPO pairs: {len(dpo)}  -> {folder}")
    if len(sft) < 100:
        print("Fine-tuning needs a few hundred CA-approved examples; keep approving answers in the app.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["retrieval", "questions", "notice", "report", "calibrate",
                                        "export-training"])
    ap.add_argument("labels", nargs="?", help="CSV for calibrate")
    ap.add_argument("--judge", action="store_true", help="also score answers with the LLM judge")
    ap.add_argument("--scan", action="store_true", help="notice eval: use the scanned JPG")
    ap.add_argument("--spec", default="evals/notice_shubh.json",
                    help="notice eval: test case file, e.g. evals/notice_sai_agro.json")
    ap.add_argument("--only", default="", help="questions eval: comma-separated ids, e.g. Q01,Q05")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--tag", default="", help="label for this run in history.csv")
    ap.add_argument("--profile", action="store_true", help="profile with cProfile")
    args = ap.parse_args()
    os.environ.setdefault("TRACE_PRINT", "0")
    fn = {"retrieval": eval_retrieval, "questions": eval_questions, "notice": eval_notice,
          "report": eval_report, "calibrate": eval_calibrate, "export-training": eval_export}[args.command]
    if args.command == "calibrate" and not args.labels:
        sys.exit("Usage: python evals.py calibrate labels.csv")
    if args.profile:
        OUT.mkdir(parents=True, exist_ok=True)
        prof = OUT / f"profile_{args.command}_{datetime.now():%Y%m%d_%H%M%S}.prof"
        cProfile.runctx("fn(args)", globals(), {"fn": fn, "args": args}, str(prof))
        print(f"\nTop functions by cumulative time (full profile: {prof}, view with: snakeviz {prof})")
        pstats.Stats(str(prof)).sort_stats("cumulative").print_stats(25)
    else:
        fn(args)


if __name__ == "__main__":
    main()