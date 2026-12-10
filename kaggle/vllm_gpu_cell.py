# Kaggle notebook cell: vLLM on the free GPU (EXPERIMENTAL - faster under many users)
# Settings: Accelerator GPU T4 x2, Internet On. Paste into ONE cell and run (install ~5-8 min).
#
# Why vLLM: continuous batching (requests join a running batch mid-generation), PagedAttention
# (KV cache in pages, no memory fragmentation) and AWQ 4-bit weights. Under several users it
# gives much higher total tokens/s than Ollama. For ONE user Ollama is about as fast.
# The T4 has no bfloat16 and limited memory, so we use float16 + the AWQ model on both GPUs.
import subprocess, time, re, os, urllib.request, json

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"   # 4-bit AWQ, fits a T4 with room for the KV cache
PORT = 8000

print("installing vLLM (several minutes)...")
r = subprocess.run("pip install -q vllm qwen-vl-utils", shell=True, capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-1500:])

cmd = ["python", "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--port", str(PORT),
       "--dtype", "half",                    # T4: float16 (no bfloat16)
       "--quantization", "awq",
       "--tensor-parallel-size", "2",        # split across both T4s -> more room for KV cache
       "--max-model-len", "16384",           # same context as the app uses with Ollama
       "--gpu-memory-utilization", "0.90",   # rest of VRAM becomes PagedAttention KV cache
       "--max-num-seqs", "16",               # up to 16 requests batched together
       "--limit-mm-per-prompt", json.dumps({"image": 4}),
       "--enforce-eager"]                    # skip CUDA-graph capture: less memory on T4
subprocess.Popen(cmd, stdout=open("vllm.log", "w"), stderr=subprocess.STDOUT)
print("starting server (model download + load can take 5-10 min) ...")
for i in range(120):
    time.sleep(10)
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5); print("OK - vLLM is up"); break
    except Exception:
        if "Error" in open("vllm.log").read()[-3000:] and i > 6:
            print(open("vllm.log").read()[-3000:]); raise SystemExit("vLLM failed to start (log above)")
else:
    raise SystemExit("vLLM did not start in 20 minutes:\n" + open("vllm.log").read()[-3000:])

if not os.path.exists("cloudflared"):
    subprocess.run("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/"
                   "cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared", shell=True)
subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
subprocess.Popen(["./cloudflared", "tunnel", "--url", f"http://localhost:{PORT}", "--no-autoupdate"],
                 stdout=open("tunnel.log", "w"), stderr=subprocess.STDOUT)
url = None
for _ in range(45):
    time.sleep(2)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("tunnel.log").read())
    if m: url = m.group(0); break
print("\n========== put these lines in your .env ==========")
print(f"LLM_PROVIDER=openai\nOPENAI_BASE_URL={url}/v1\nOPENAI_MODEL={MODEL}\nOPENAI_API_KEY=not-needed")
