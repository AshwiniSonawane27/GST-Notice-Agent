# Running the GST Notice Assistant in VS Code (Windows)

## 1. Install the tools (once)

1. **Python 3.11 or 3.12** from python.org. On the first installer screen, tick
   **"Add python.exe to PATH"**. (Avoid 3.13 for now; some packages may lag behind.)
2. **VS Code** from code.visualstudio.com.
3. In VS Code, open Extensions (`Ctrl+Shift+X`) and install **Python** (by Microsoft).
   It also installs Pylance and the debugger.
4. Optional, only for scanned law PDFs: install **Tesseract OCR** (the UB Mannheim Windows
   build) and add its folder to PATH. Notices don't need it.

Check in a new terminal:
```
python --version
```

## 2. Open the project

1. Unzip `gst-notice-agent.zip` to a simple path, e.g. `D:\Projects\gst-notice-agent`.
2. VS Code: **File > Open Folder** and select that folder. Click **Yes, I trust the authors**.
3. Open a terminal: **Terminal > New Terminal** (`Ctrl+``).

## 3. Create a virtual environment and install packages

In the terminal:
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
The prompt now starts with `(.venv)`. The install takes a few minutes (it includes PyTorch for
the embedding model).

If PowerShell says "running scripts is disabled", run this once and try again:
```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then select the interpreter: `Ctrl+Shift+P` > **Python: Select Interpreter** > choose the one
showing `.venv`.

## 4. Set up the free AI model (Ollama)

Everything in this project can run free on your own PC. No API key is needed, and client
data never leaves your computer.

1. Download and install **Ollama** from ollama.com (Windows installer). It runs in the
   background; you'll see its icon in the system tray.
2. In the VS Code terminal, download the model (about 6 GB, once):
   ```
   ollama pull qwen2.5vl:7b
   ```
   This model reads both text and images, so it can read scanned notices.
   If your PC has 8 GB RAM or less, use a smaller one instead: `ollama pull qwen2.5vl:3b`
   and set `OLLAMA_MODEL=qwen2.5vl:3b` in `.env`.
   (If a model name isn't found, check ollama.com/library for the current vision models.)
3. Create your settings file:
   ```
   copy .env.example .env
   ```
   It already has `LLM_PROVIDER=ollama`, so no changes are needed.

Check it works: `ollama run qwen2.5vl:7b "Say hello"` should print a reply (type `/bye` to exit).

**Speed:** on a laptop without a graphics card, one notice can take several minutes.
That's normal. With an NVIDIA GPU it's much faster.

**Optional, paid:** to use Claude instead, set `LLM_PROVIDER=anthropic` and
`ANTHROPIC_API_KEY=...` in `.env`, or switch in the app's sidebar.

## 5. Build the knowledge base

1. `law_library` already holds `Volume_I.pdf` and `Volume_II.pdf` (ICAI Background Material
   on GST) and `manifest.csv` lists them. Nothing to edit.
2. Check the chunking first (fast, no AI model needed):
   ```
   python check_chunks.py
   ```
3. Build the knowledge base. `--rebuild` clears anything indexed earlier:
   ```
   python build_kb.py --rebuild
   ```
The first run downloads the embedding model (about 130 MB). After that it works offline.
Re-run `python build_kb.py` whenever you add documents; unchanged files are skipped.

## 6. Run the app

```
streamlit run app.py
```
Your browser opens at http://localhost:8501. Or press **F5** in VS Code and pick
**Run app (Streamlit)** to run with the debugger (breakpoints work in any .py file).

Stop the app with `Ctrl+C` in the terminal.

## 7. Test with the sample data

1. **Analyse a notice** tab: upload a notice PDF or photo.
2. Upload the three files from `sample_data\` as returns data.
3. Click **Analyse notice**, review each allegation, then download the Word draft.

## Every time you come back

```
.venv\Scripts\activate
streamlit run app.py
```

## Common problems

| Problem | Fix |
|---|---|
| `python` not recognised | Reinstall Python with "Add to PATH" ticked, then restart VS Code |
| `No module named ...` | The venv isn't active: run `.venv\Scripts\activate`, check the interpreter |
| `Ollama is not running` | Open the Ollama app from the Start menu, then click "Retry connection" |
| `Model ... is not downloaded` | Run the `ollama pull ...` command shown in the error |
| Analysis is very slow or the PC freezes | Use `qwen2.5vl:3b`, or set `OLLAMA_CTX=8192` in `.env` |
| JSON errors from the model | Small local models sometimes return bad JSON; click Analyse again, or try a larger model |
| `ANTHROPIC_API_KEY is not set` | Only if using Claude: add the key to `.env` |
| Torch install fails | Use Python 3.11 or 3.12, upgrade pip, then reinstall |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Wrong answers after adding PDFs | Run `python build_kb.py --rebuild` |
