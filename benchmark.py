"""Load and concurrency benchmark for the model server (Ollama or any OpenAI-compatible server
such as vLLM). Measures, per concurrency level:

    TTFT     time to first token           (p50 / p95)
    ITL      inter-token latency            (p50)
    E2E      end-to-end request time        (p50 / p95)
    TPS      output tokens per second, all users together (throughput)
    RPS      completed requests per second
    errors   failed / timed-out requests
    memory   VRAM in use (Ollama /api/ps, or nvidia-smi on this PC), RAM and CPU of this PC

    python benchmark.py                               # levels 1,2,4,8 with the .env model server
    python benchmark.py --levels 1,5,10,25,50 --prompt rag --max-tokens 300
    python benchmark.py --provider openai             # vLLM / Groq (OPENAI_BASE_URL in .env)

--prompt short = a one-line question; --prompt rag = a realistic ~2,500-token prompt with law
passages (what the app really sends). Results: data/benchmarks/<time>.csv and a Markdown table.

What to expect: Ollama serves OLLAMA_NUM_PARALLEL requests at once (default 1-4; set it on the
server) and queues the rest, so TTFT grows with users while TPS flattens. vLLM batches requests
continuously, so its TPS keeps rising with users until VRAM (KV cache) is full."""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

from config import settings

SHORT = "In two sentences: what is the time limit to claim input tax credit under GST in India?"
RAG_PASSAGE = ("CGST Act Section 16 - Eligibility and conditions for taking input tax credit. (2) Notwithstanding "
               "anything contained in this section, no registered person shall be entitled to the credit of any "
               "input tax in respect of any supply of goods or services or both to him unless - (a) he is in "
               "possession of a tax invoice or debit note; (aa) the details of the invoice or debit note have been "
               "furnished by the supplier in the statement of outward supplies and such details have been "
               "communicated to the recipient; (b) he has received the goods or services; (c) the tax charged in "
               "respect of such supply has been actually paid to the Government. ")


def rag_prompt() -> str:
    sources = "\n\n".join(f"[S{i}] {RAG_PASSAGE * 2}" for i in range(1, 9))
    return (f"SOURCES:\n{sources}\n\nQUESTION: Explain the conditions for claiming ITC under Section 16(2), "
            "citing sources as [S#].")


def one_request(provider: str, prompt: str, max_tokens: int, timeout: int) -> dict:
    t0 = time.perf_counter()
    ttft, chunks, out_tokens = None, 0, None
    try:
        if provider == "ollama":
            r = requests.post(f"{settings.ollama_host.rstrip('/')}/api/chat", stream=True, timeout=(30, timeout),
                              json={"model": settings.ollama_model, "stream": True, "keep_alive": "30m",
                                    "messages": [{"role": "user", "content": prompt}],
                                    "options": {"num_predict": max_tokens, "temperature": 0.1,
                                                "num_ctx": settings.ollama_ctx}})
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                m = json.loads(line)
                if m.get("message", {}).get("content"):
                    ttft = ttft if ttft is not None else time.perf_counter() - t0
                    chunks += 1
                if m.get("done"):
                    out_tokens = m.get("eval_count")
                    break
        else:
            r = requests.post(f"{settings.openai_base_url.rstrip('/')}/chat/completions", stream=True,
                              timeout=(30, timeout),
                              headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                              json={"model": settings.openai_model, "stream": True, "max_tokens": max_tokens,
                                    "temperature": 0.1, "stream_options": {"include_usage": True},
                                    "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                m = json.loads(data)
                if m.get("usage"):
                    out_tokens = m["usage"].get("completion_tokens")
                for c in m.get("choices", []):
                    if (c.get("delta") or {}).get("content"):
                        ttft = ttft if ttft is not None else time.perf_counter() - t0
                        chunks += 1
        e2e = time.perf_counter() - t0
        return {"ok": True, "ttft": ttft, "e2e": e2e, "tokens": out_tokens or chunks,
                "itl_ms": 1000 * (e2e - ttft) / max(chunks - 1, 1) if ttft is not None and chunks > 1 else None}
    except Exception as e:
        return {"ok": False, "e2e": time.perf_counter() - t0, "error": str(e)[:200]}


class ResourceSampler(threading.Thread):
    """Samples VRAM / RAM / CPU every second while a level runs."""

    def __init__(self, provider: str):
        super().__init__(daemon=True)
        self.provider, self.stop, self.samples = provider, threading.Event(), []

    def sample(self) -> dict:
        s = {}
        try:
            import psutil
            s["cpu_pct"] = psutil.cpu_percent(interval=None)
            s["ram_gb"] = round(psutil.virtual_memory().used / 1e9, 2)
        except ImportError:
            pass
        if self.provider == "ollama":
            try:
                ps = requests.get(f"{settings.ollama_host.rstrip('/')}/api/ps", timeout=5).json()
                s["vram_gb"] = round(sum(m.get("size_vram", 0) for m in ps.get("models", [])) / 1e9, 2)
            except Exception:
                pass
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()
                s["gpu_util_pct"] = max(float(x.split(",")[0]) for x in out)
                s["vram_gb"] = round(sum(float(x.split(",")[1]) for x in out) / 1024, 2)
            except Exception:
                pass
        return s

    def run(self):
        while not self.stop.is_set():
            self.samples.append(self.sample())
            time.sleep(1)

    def peak(self, key):
        vals = [s[key] for s in self.samples if key in s]
        return max(vals) if vals else None


def pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(round((len(vals) - 1) * p / 100)))], 3)


def run_level(provider, users, n_requests, prompt, max_tokens, timeout) -> dict:
    sampler = ResourceSampler(provider)
    sampler.start()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=users) as pool:
        results = list(pool.map(lambda _: one_request(provider, prompt, max_tokens, timeout), range(n_requests)))
    wall = time.perf_counter() - t0
    sampler.stop.set()
    ok = [r for r in results if r["ok"]]
    return {
        "users": users, "requests": n_requests, "ok": len(ok), "errors": len(results) - len(ok),
        "ttft_p50_s": pct([r["ttft"] for r in ok], 50), "ttft_p95_s": pct([r["ttft"] for r in ok], 95),
        "itl_p50_ms": pct([r["itl_ms"] for r in ok], 50),
        "e2e_p50_s": pct([r["e2e"] for r in ok], 50), "e2e_p95_s": pct([r["e2e"] for r in ok], 95),
        "throughput_tps": round(sum(r["tokens"] for r in ok) / wall, 1) if ok else 0,
        "per_user_tps": round(statistics.mean(r["tokens"] / max(r["e2e"] - (r["ttft"] or 0), 1e-6) for r in ok), 1)
        if ok else 0,
        "rps": round(len(ok) / wall, 3), "wall_s": round(wall, 1),
        "peak_vram_gb": sampler.peak("vram_gb"), "peak_gpu_util_pct": sampler.peak("gpu_util_pct"),
        "peak_ram_gb": sampler.peak("ram_gb"), "peak_cpu_pct": sampler.peak("cpu_pct"),
        "first_error": next((r["error"] for r in results if not r["ok"]), ""),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", default=settings.provider if settings.provider in ("ollama", "openai") else "ollama",
                    choices=["ollama", "openai"])
    ap.add_argument("--levels", default="1,2,4,8", help="concurrent users per level")
    ap.add_argument("--requests", type=int, default=0, help="requests per level (default 2 x users, min 4)")
    ap.add_argument("--prompt", choices=["short", "rag"], default="rag")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    prompt = SHORT if args.prompt == "short" else rag_prompt()
    model = settings.ollama_model if args.provider == "ollama" else settings.openai_model
    print(f"Benchmark: {args.provider} / {model}, prompt={args.prompt}, max_tokens={args.max_tokens}")
    print("Warm-up request (loads the model) ...")
    warm = one_request(args.provider, SHORT, 16, args.timeout)
    if not warm["ok"]:
        raise SystemExit(f"Model server not reachable: {warm.get('error')}")
    rows = []
    for users in [int(x) for x in args.levels.split(",")]:
        n = args.requests or max(4, users * 2)
        print(f"\n{users} concurrent users, {n} requests ...", flush=True)
        row = run_level(args.provider, users, n, prompt, args.max_tokens, args.timeout)
        row.update({"engine": f"{args.provider}:{model}", "prompt": args.prompt})
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("ok", "errors", "ttft_p50_s", "e2e_p95_s", "throughput_tps",
                                             "rps", "peak_vram_gb")}))
        if row["errors"] == n:
            print("Every request failed at this level; stopping (server overloaded or out of memory).")
            break
    folder = Path(settings.data_dir) / "benchmarks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now():%Y%m%d_%H%M%S}{'_' + args.tag if args.tag else ''}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n| Engine | Users | TTFT p50 | TTFT p95 | E2E p95 | Throughput (tok/s) | RPS | Errors | Peak VRAM |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['engine']} | {r['users']} | {r['ttft_p50_s']}s | {r['ttft_p95_s']}s | {r['e2e_p95_s']}s | "
              f"{r['throughput_tps']} | {r['rps']} | {r['errors']} | {r['peak_vram_gb'] or '-'} GB |")
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
