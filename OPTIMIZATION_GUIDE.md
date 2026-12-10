# Optimization guide

How to measure, compare and improve the GST Notice Agent. Every change should be measured
against a baseline, and kept only if the numbers improve.

## 1. Install the new packages

```
.venv\Scripts\activate
pip install -r requirements.txt
```

Two new settings files are worth copying from `.env.example` into your `.env`:
the **Retrieval** block and the **Agent behaviour** block. Settings missing from `.env` use
the defaults shown in `.env.example`.

The first question after this update downloads the reranker model (~1.1 GB, once).
On a slow PC use `RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` (90 MB) instead.

## 2. Record the baseline (do this before changing any setting)

| Command | What it measures | Needs the AI model? |
|---|---|---|
| `python evals.py retrieval --tag baseline` | Is the right section found? hit@3, hit@8, MRR, with and without the section number in the question | No (fast) |
| `python evals.py questions --tag baseline` | 23 questions: are the expected facts in the answer, is the source found, time per answer | Yes |
| `python evals.py notice --tag baseline` | Shubh notice: 13 checks (type, GSTIN, period, amounts, totals, draft parts) | Yes |
| `python evals.py notice --scan --tag baseline` | The same, reading the scanned JPG | Yes |
| `python benchmark.py --levels 1,2,4 --tag baseline` | TTFT, ITL, end-to-end, throughput, RPS, VRAM under 1/2/4 users | Yes |
| `python evals.py report` | Summary of every request so far: latency per step, TTFT, tokens/s, quality checks | No |

Every run is appended to `data/evals/history.csv` - open it in Excel to compare runs.

## 3. Compare settings one at a time

Change ONE setting in `.env`, re-run the same eval with a new `--tag`, compare in history.csv:

| Experiment | Change in .env | Re-run |
|---|---|---|
| Keyword search on/off | `HYBRID_SEARCH=0` vs `1` | `evals.py retrieval` |
| Reranker on/off, small vs base | `RERANK=0` / `RERANK_MODEL=...` | `evals.py retrieval`, then `questions` |
| Agent depth | `AGENT_MODE=fast` / `balanced` / `thorough` | `evals.py questions`, `notice` |
| Notice reading | `NOTICE_READ_MODE=ocr` / `auto` / `both` | `evals.py notice --scan` |
| Model size | `OLLAMA_MODEL=qwen2.5vl:3b` vs `7b` | `questions`, `notice`, `benchmark.py` |
| Engine | Ollama vs vLLM (`LLM_PROVIDER=openai`) | `benchmark.py --levels 1,4,8,16` |

Result table to fill (Step 5):

| Scenario | Users | Engine / quantization | TTFT p50 | Throughput tok/s | Peak VRAM | Question accuracy | Notice checks |
|---|---|---|---|---|---|---|---|
| Baseline | 1 | Ollama qwen2.5vl:7b Q4 | | | | | |
| Optimized | 1 | ... | | | | | |

## 4. Where the time goes (profiling)

- `python evals.py report` lists the time per step (extract, retrieve, rerank, decide, check, draft)
  and per LLM call (model load, prompt processing, generation). This is the model-side profile:
  long *prompt processing* means prompts are too big; low *tokens/s* means the hardware is the limit.
- `python evals.py questions --profile` profiles the Python side with cProfile. View the file it
  prints with `pip install snakeviz` then `snakeviz <file>`.
- `py-spy top -- python evals.py questions` shows live where Python spends time (pip install py-spy).

## 5. GPU engines on Kaggle

- `kaggle/ollama_gpu_cell.py` - Ollama with flash attention, 8-bit KV cache and 4 parallel requests.
- `kaggle/vllm_gpu_cell.py` - vLLM (continuous batching, PagedAttention, AWQ 4-bit). Experimental:
  use it when several people use the app at once. Prints the `.env` lines to use.

## 6. Quality loop (judge, memory, training data)

- Positions and answers are checked automatically (citations, invented sections, invented amounts,
  arithmetic). In `balanced`/`thorough` mode a judge reviews and the model revises once.
- Click **Save as CA-approved** on good positions and answers. Similar future cases are decided
  consistently, and the examples become training data.
- Judge calibration: make `labels.csv` with columns `question,answer,ca_score` (1-5, scored by a CA,
  20+ rows), then `python evals.py calibrate labels.csv`. Aim for kappa above 0.6. If it is lower,
  set `JUDGE_MODEL` to a bigger model or tighten the rubric in `judge.py`.
- `python evals.py export-training` writes `data/training/sft.jsonl` (and `dpo.jsonl`) from the
  approved items, ready for LoRA fine-tuning once there are a few hundred examples.

## 7. MCP server

`python mcp_server.py` exposes `search_gst_law`, `get_provision`, `ask_gst_question` and
`list_knowledge_base` to Claude Desktop, VS Code agents or n8n. See the top of `mcp_server.py`
for the Claude Desktop configuration. Client notices are never sent through MCP.
