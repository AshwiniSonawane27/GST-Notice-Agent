"""LLM providers behind one interface.

- "ollama":    free, runs on your own computer (no API key, no data leaves your PC), or on a
               Kaggle GPU through a tunnel.
- "openai":    any OpenAI-compatible server: vLLM (continuous batching, AWQ quantization,
               PagedAttention) on a Kaggle GPU, Groq's free tier, LM Studio, llama.cpp server.
- "anthropic": Claude via the paid API (best quality for drafting).

Every call is streamed and measured (time to first token, inter-token latency, end-to-end
time, tokens/s) into the current trace - see tracing.py.

The agent passes content in one format (text, image and PDF blocks); each provider
converts it to what its API expects."""
import base64
import json
import re
import time
from typing import Any

from config import settings
from tracing import record_llm_call


def file_block(data: bytes, mime: str) -> dict:
    """Wrap an uploaded notice (PDF or image) as a content block."""
    b64 = base64.standard_b64encode(data).decode()
    if mime == "application/pdf":
        return {"type": "document",
                "source": {"type": "base64", "media_type": "application/pdf", "data": b64}}
    if mime == "image/jpg":
        mime = "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating ```json fences or stray prose around it."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not starts:
        raise ValueError(f"Model did not return JSON:\n{text[:500]}")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    return json.loads(cleaned[start:end + 1])


class BaseLLM:
    compact = False  # True = smaller prompts for models with less context / capacity
    name = "llm"

    def _chat(self, system: str, messages: list[dict], max_tokens: int, json_mode: bool) -> str:
        raise NotImplementedError

    def chat(self, system: str, messages: list[dict], max_tokens: int = 4000) -> str:
        return self._chat(system, messages, max_tokens, json_mode=False)

    def complete(self, system: str, content: str | list, max_tokens: int = 4000) -> str:
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        return self.chat(system, [{"role": "user", "content": content}], max_tokens)

    def complete_json(self, system: str, content: str | list, max_tokens: int = 4000) -> Any:
        system = system + "\n\nRespond with valid JSON only: no markdown fences, no commentary."
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        text = self._chat(system, [{"role": "user", "content": content}], max_tokens, json_mode=True)
        try:
            return parse_json(text)
        except (ValueError, json.JSONDecodeError):
            fixed = self._chat("You repair malformed JSON. Return only the corrected JSON.",
                               [{"role": "user", "content": text}], max_tokens, json_mode=True)
            return parse_json(fixed)


# ---------------------------------------------------------------- Anthropic (paid)
class AnthropicLLM(BaseLLM):
    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        import anthropic
        key = api_key or settings.anthropic_api_key
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        self.client = anthropic.Anthropic(api_key=key)
        self.model = model or settings.model

    def _chat(self, system, messages, max_tokens, json_mode):
        t0 = time.perf_counter()
        ttft, chunks, parts = None, 0, []
        try:
            with self.client.messages.stream(model=self.model, max_tokens=max_tokens,
                                             system=system, messages=messages) as stream:
                for text in stream.text_stream:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    parts.append(text)
                usage = stream.get_final_message().usage
            record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft,
                            chunks=chunks, prompt_tokens=usage.input_tokens,
                            completion_tokens=usage.output_tokens, json_mode=json_mode,
                            max_tokens=max_tokens)
        except Exception as e:
            record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft,
                            chunks=chunks, prompt_tokens=None, completion_tokens=None,
                            json_mode=json_mode, max_tokens=max_tokens, error=str(e)[:300])
            raise
        return "".join(parts)


# ---------------------------------------------------------------- shared helpers
def _blocks_to_text_and_images(content, vision: bool) -> tuple[str, list[str]]:
    """Agent content blocks -> (text, base64 images) using the multimodal notice reader."""
    from notice_reader import read_image, read_pdf
    if isinstance(content, str):
        return content, []
    texts, images = [], []
    for block in content:
        if block["type"] == "text":
            texts.append(block["text"])
        elif block["type"] == "image":
            text, imgs = read_image(base64.b64decode(block["source"]["data"]), vision)
            if text:
                texts.insert(0, "NOTICE TEXT (OCR):\n" + text)
            images.extend(imgs)
        elif block["type"] == "document":
            text, imgs = read_pdf(base64.b64decode(block["source"]["data"]), vision,
                                  settings.ollama_max_pages, settings.ollama_dpi)
            texts.insert(0, "DOCUMENT TEXT:\n" + text)
            images.extend(imgs)
    return "\n\n".join(texts), images


def _redactor_for(url: str):
    from privacy import Redactor, is_remote
    return Redactor() if settings.redact_remote and is_remote(url) else None


# ---------------------------------------------------------------- Ollama (free, local or Kaggle)
class OllamaLLM(BaseLLM):
    name = "ollama"
    compact = True

    def __init__(self, model: str | None = None, host: str | None = None):
        import requests
        self.requests = requests
        self.model = model or settings.ollama_model
        self.host = (host or settings.ollama_host).rstrip("/")
        try:
            tags = requests.get(f"{self.host}/api/tags", timeout=30).json()
        except Exception:
            raise RuntimeError(f"Ollama is not running at {self.host}. Install it from ollama.com "
                               "and make sure the Ollama app is open.")
        names = [m["name"] for m in tags.get("models", [])]
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            raise RuntimeError(f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
                               + (f"  (installed: {', '.join(names)})" if names else ""))
        # vision models: qwen2.5vl, llava, gemma3, llama3.2-vision, minicpm-v ...
        self.vision = bool(re.search(r"vl|llava|vision|gemma3|minicpm|moondream", self.model, re.I))

    def _convert(self, message: dict, red) -> dict:
        text, images = _blocks_to_text_and_images(message["content"], self.vision)
        out = {"role": message["role"], "content": red.mask(text) if red else text}
        if images:
            out["images"] = images
        return out

    def _post(self, payload):
        """POST to Ollama. If the tunnel drops (HTTP 502/503/504/524/530 or a connection error),
        wait and try again up to 4 times before giving up."""
        last = ""
        for attempt in range(4):
            try:
                r = self.requests.post(f"{self.host}/api/chat", json=payload, stream=True,
                                       timeout=(30, settings.ollama_timeout))
                if r.status_code not in (502, 503, 504, 524, 530):
                    return r
                last = f"HTTP {r.status_code}"
            except (self.requests.ConnectionError, self.requests.Timeout) as e:
                last = str(e)[:150]
            print(f"   server not reachable ({last}); retrying in {15 * (attempt + 1)}s", flush=True)
            time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"Model server unreachable after 4 tries ({last}). "
                           "Is the Kaggle session still running? Re-run the cell and update OLLAMA_HOST in .env.")

    def _chat(self, system, messages, max_tokens, json_mode):
        red = _redactor_for(self.host)
        payload = {
            "model": self.model, "stream": True,
            "messages": [{"role": "system", "content": system}] + [self._convert(m, red) for m in messages],
            "options": {"num_ctx": settings.ollama_ctx, "num_predict": max_tokens, "temperature": 0.1},
            "keep_alive": "30m",  # keep the model in memory between the steps of one analysis
        }
        if json_mode:
            payload["format"] = "json"
        # Streaming: the answer arrives piece by piece, so we can measure time to first token,
        # and a tunnel (Kaggle + Cloudflare) does not cut the request after ~100 s (error 524).
        t0 = time.perf_counter()
        ttft, chunks, parts, final = None, 0, [], {}
        try:
            r = self._post(payload)
            if r.status_code != 200:
                raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("error"):
                    raise RuntimeError(f"Ollama error: {msg['error']}")
                piece = msg.get("message", {}).get("content", "")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    parts.append(piece)
                if msg.get("done"):
                    final = msg
                    break
        except Exception as e:
            record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft,
                            chunks=chunks, prompt_tokens=None, completion_tokens=None,
                            json_mode=json_mode, max_tokens=max_tokens, error=str(e)[:300])
            raise
        ns = 1e9  # Ollama reports durations in nanoseconds
        record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft,
                        chunks=chunks, prompt_tokens=final.get("prompt_eval_count"),
                        completion_tokens=final.get("eval_count"),
                        gen_seconds=(final.get("eval_duration") or 0) / ns or None,
                        load_s=(final.get("load_duration") or 0) / ns,
                        prompt_eval_s=(final.get("prompt_eval_duration") or 0) / ns,
                        json_mode=json_mode, max_tokens=max_tokens)
        text = "".join(parts)
        return red.unmask(text) if red else text


# ---------------------------------------------------------------- OpenAI-compatible (vLLM, Groq ...)
class OpenAICompatLLM(BaseLLM):
    """Any server speaking the OpenAI /v1/chat/completions API. Use it for vLLM on a Kaggle GPU
    (continuous batching + AWQ quantization + PagedAttention KV cache) or Groq's free tier."""
    name = "openai"
    compact = True

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        import requests
        self.requests = requests
        self.model = model or settings.openai_model
        self.base = (base_url or settings.openai_base_url).rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key or settings.openai_api_key}"}
        self.vision = settings.openai_vision
        try:
            r = requests.get(f"{self.base}/models", headers=self.headers, timeout=30)
            r.raise_for_status()
            names = [m.get("id") for m in r.json().get("data", [])]
        except Exception as e:
            raise RuntimeError(f"No OpenAI-compatible server at {self.base} ({e}). "
                               "Check OPENAI_BASE_URL and OPENAI_API_KEY in .env.")
        if names and self.model not in names:
            raise RuntimeError(f"Model '{self.model}' is not served at {self.base}. Available: {', '.join(names[:8])}")

    def _convert(self, message: dict, red) -> dict:
        text, images = _blocks_to_text_and_images(message["content"], self.vision)
        text = red.mask(text) if red else text
        if not images:
            return {"role": message["role"], "content": text}
        parts = [{"type": "text", "text": text}]
        parts += [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}} for b in images]
        return {"role": message["role"], "content": parts}

    def _chat(self, system, messages, max_tokens, json_mode):
        red = _redactor_for(self.base)
        payload = {"model": self.model, "stream": True, "temperature": 0.1, "max_tokens": max_tokens,
                   "stream_options": {"include_usage": True},
                   "messages": [{"role": "system", "content": system}] +
                               [self._convert(m, red) for m in messages]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        ttft, chunks, parts, usage = None, 0, [], {}
        try:
            r = self.requests.post(f"{self.base}/chat/completions", json=payload, headers=self.headers,
                                   stream=True, timeout=(30, settings.ollama_timeout))
            if r.status_code != 200:
                raise RuntimeError(f"Server error {r.status_code}: {r.text[:300]}")
            for line in r.iter_lines():
                if not line or not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                msg = json.loads(data)
                if msg.get("usage"):
                    usage = msg["usage"]
                for choice in msg.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks += 1
                        parts.append(piece)
        except Exception as e:
            record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft,
                            chunks=chunks, prompt_tokens=None, completion_tokens=None,
                            json_mode=json_mode, max_tokens=max_tokens, error=str(e)[:300])
            raise
        record_llm_call(self.name, self.model, e2e_s=time.perf_counter() - t0, ttft_s=ttft, chunks=chunks,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens") or chunks,
                        json_mode=json_mode, max_tokens=max_tokens)
        text = "".join(parts)
        return red.unmask(text) if red else text


# ---------------------------------------------------------------- factory
def make_llm(provider: str | None = None, model: str | None = None, api_key: str | None = None) -> BaseLLM:
    provider = (provider or settings.provider).lower()
    if provider == "ollama":
        return OllamaLLM(model=model)
    if provider == "openai":
        return OpenAICompatLLM(model=model, api_key=api_key or None)
    if provider == "anthropic":
        return AnthropicLLM(api_key=api_key, model=model)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'ollama', 'openai' or 'anthropic'.")


LLM = BaseLLM  # backwards-compatible name used in type hints