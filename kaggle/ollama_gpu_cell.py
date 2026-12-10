# Kaggle notebook cell: Ollama on the free GPU + Cloudflare tunnel (Settings: GPU T4 x2, Internet On)
# Paste into ONE cell and run. Safe to re-run. Prints the two lines for your .env at the end.
import subprocess, os, time, re, shutil, urllib.request

MODEL = "qwen2.5vl:7b"
def ok(msg): print("OK   -", msg)
def stop(msg): raise SystemExit("PROBLEM - " + msg)

try:
    urllib.request.urlopen("https://ollama.com", timeout=15); ok("internet")
except Exception as e:
    stop(f"no internet ({e}). Turn on Internet in Settings (needs phone verification).")
gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout.strip()
if not gpu: stop("no GPU. Settings > Accelerator > GPU T4 x2, then restart the session.")
ok("GPU: " + gpu.replace("\n", ", "))
if not shutil.which("ollama"):
    print("installing Ollama (1-2 min)...")
    subprocess.run("apt-get -qq update && apt-get -qq install -y zstd > /dev/null", shell=True)
    r = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, capture_output=True, text=True)
    if not shutil.which("ollama"): stop("Ollama install failed:\n" + r.stderr[-1500:])
ok("Ollama installed")

def ollama_up():
    try: urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3); return True
    except Exception: return False
if not ollama_up():
    env = dict(os.environ, OLLAMA_HOST="0.0.0.0:11434", OLLAMA_ORIGINS="*", OLLAMA_KEEP_ALIVE="30m",
               OLLAMA_FLASH_ATTENTION="1",      # faster attention, less memory
               OLLAMA_KV_CACHE_TYPE="q8_0",     # KV cache in 8-bit: half the memory, ~same quality
               OLLAMA_NUM_PARALLEL="4")         # serve 4 requests at once (benchmark.py shows the effect)
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open("ollama.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(30):
        time.sleep(1)
        if ollama_up(): break
if not ollama_up(): stop("Ollama server did not start:\n" + open("ollama.log").read()[-1500:])
ok("Ollama server running")
if MODEL not in urllib.request.urlopen("http://localhost:11434/api/tags").read().decode():
    print(f"downloading {MODEL} ...")
    subprocess.run(["ollama", "pull", MODEL])
ok(f"model {MODEL} ready")

if not os.path.exists("cloudflared"):
    subprocess.run("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/"
                   "cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared", shell=True)
subprocess.run("pkill -f 'cloudflared tunnel'", shell=True)
subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:11434", "--http-host-header",
                  "localhost:11434", "--no-autoupdate"], stdout=open("tunnel.log", "w"), stderr=subprocess.STDOUT)
url = None
for _ in range(45):
    time.sleep(2)
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", open("tunnel.log").read())
    if m: url = m.group(0); break
if not url: stop("tunnel did not start:\n" + open("tunnel.log").read()[-1500:])
time.sleep(5)
try:
    body = urllib.request.urlopen(url + "/api/tags", timeout=30).read().decode()
    ok("tunnel works" if MODEL in body else "tunnel answered but model not listed")
except Exception as e:
    print("WARNING - tunnel test failed, wait 30 s and try your PC anyway:", e)
print("\n========== put these lines in your .env ==========")
print("LLM_PROVIDER=ollama\nOLLAMA_HOST=" + url + "\nOLLAMA_MODEL=" + MODEL)