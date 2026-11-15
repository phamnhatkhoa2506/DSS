"""LLM backends. Local HuggingFace chat model on CPU (default) + a deterministic mock for tests."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path


class LLM:
    name = "base"

    def generate(self, system: str, user: str, max_new_tokens: int = 128) -> str:  # pragma: no cover
        raise NotImplementedError


class MockLLM(LLM):
    """Returns the candidates in their given order. For unit tests / offline smoke runs only."""

    name = "mock"

    def generate(self, system: str, user: str, max_new_tokens: int = 128) -> str:
        import re

        nums = re.findall(r"^\[(\d+)\]", user, flags=re.M)
        return "\n".join(f"[{n}]" for n in nums[:10])


class HFChat(LLM):
    """Greedy-decoding wrapper around a HuggingFace causal chat model (paper uses temperature 0)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", dtype: str | None = None, threads: int | None = None):
        """model_id may end with ':4bit' (bitsandbytes NF4, for 7B models on a 16GB T4). GPU is used when present."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        four_bit = model_id.endswith(":4bit")
        hf_id = model_id.removesuffix(":4bit")
        cuda = torch.cuda.is_available()
        self.name = model_id
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        kw: dict = {"dtype": getattr(torch, dtype or ("float16" if cuda else "float32"))}
        if four_bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, **kw).eval()
        if cuda and not four_bit:
            self.model.to("cuda")
        self.device = next(self.model.parameters()).device
        self._lock = threading.Lock()  # one generation at a time

    def generate(self, system: str, user: str, max_new_tokens: int = 128) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt").to(self.device)
        with self._lock, self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _generate_batch(self, system: str, users: list[str], max_new_tokens: int = 400,
                    temperature: float = 0.8, top_p: float = 0.9) -> list[str]:
    """Batched (left-padded) sampling; temperature 0 = greedy. Used to write synthetic dialogues on GPU."""
    texts = [self.tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}],
                                          tokenize=False, add_generation_prompt=True) for u in users]
    self.tok.padding_side = "left"
    enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
    sample = temperature > 0
    with self._lock, self.torch.inference_mode():
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=sample,
                                  temperature=temperature if sample else None, top_p=top_p if sample else None,
                                  top_k=None, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
    n = enc["input_ids"].shape[1]
    return [self.tok.decode(o[n:], skip_special_tokens=True).strip() for o in out]


HFChat.generate_batch = _generate_batch  # type: ignore[attr-defined]


class CachedLLM(LLM):
    """Disk cache keyed by (model, prompt): evaluation is resumable and re-runs are free."""

    def __init__(self, inner: LLM, path: str | Path):
        self.inner, self.path = inner, Path(path)
        self.name = inner.name
        self.cache: dict[str, str] = {}
        self.latencies: list[float] = []
        self._wlock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[r["key"]] = r["out"]

    def generate(self, system: str, user: str, max_new_tokens: int = 128) -> str:
        key = hashlib.sha1(f"{self.inner.name}\x00{max_new_tokens}\x00{system}\x00{user}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        t = time.time()
        out = self.inner.generate(system, user, max_new_tokens)
        self.latencies.append(time.time() - t)
        with self._wlock:  # thread-safe append (parallel API requests)
            self.cache[key] = out
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "out": out}, ensure_ascii=False) + "\n")
        return out


def _load_env() -> None:
    """Minimal .env loader (KEY=VALUE lines) so API keys stay out of the code. Looks next to the project and one level up."""
    import os

    for p in (Path(__file__).resolve().parent.parent / ".env", Path(__file__).resolve().parent.parent.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


class NIMChat(LLM):
    """NVIDIA NIM (OpenAI-compatible chat API). Keys NVIDIA_API_KEY, NVIDIA_API_KEY_2... are rotated on rate limits."""

    BASE = "https://integrate.api.nvidia.com/v1/chat/completions"

    def __init__(self, model: str, timeout: float = 180.0, retries: int = 14, rpm: float = 40.0):
        import os

        _load_env()
        self.keys = [v for k, v in sorted(os.environ.items()) if k.startswith("NVIDIA_API_KEY") and v]
        if not self.keys:
            raise RuntimeError("no NVIDIA_API_KEY in environment/.env")
        self.no_think = "nemotron" in model  # answer directly instead of burning the token budget on hidden reasoning
        self.name = f"nim:{model}" + ("/nothink" if self.no_think else "")  # part of the LLM-cache key
        self.model, self.timeout, self.retries = model, timeout, retries
        self._i = 0
        self._lock = threading.Lock()
        self._gap, self._next = 60.0 / rpm, 0.0  # global request spacing: stay under the account's requests/minute

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._gap
        if wait:
            time.sleep(wait)

    def generate(self, system: str, user: str, max_new_tokens: int = 128) -> str:
        import re

        import requests

        # reasoning models spend tokens on hidden thinking: give them room, answers still stop early
        body = {"model": self.model, "temperature": 0, "max_tokens": max(max_new_tokens, 1024),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        err = ""
        for attempt in range(self.retries):
            with self._lock:
                key = self.keys[self._i % len(self.keys)]
            self._throttle()
            try:
                r = requests.post(self.BASE, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout)
            except requests.RequestException as e:
                err = type(e).__name__
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                choice = r.json()["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                if not text and choice.get("finish_reason") == "length" and body["max_tokens"] < 4096:
                    body["max_tokens"] = 4096  # thinking used the whole budget: retry once with more room
                    continue
                return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            err = f"HTTP {r.status_code}"
            if r.status_code in (429, 500, 502, 503, 504):
                with self._lock:
                    self._i += 1  # switch to the next key
                time.sleep(min(3 * 2 ** attempt, 60))  # rate limited: back off up to a minute
                continue
            raise RuntimeError(f"NIM {self.model}: HTTP {r.status_code} {r.text[:200]}")
        raise RuntimeError(f"NIM {self.model}: failed after {self.retries} tries ({err})")


def load_llm(spec: str, cache: str | Path | None = None) -> LLM:
    """spec: 'mock', 'nim:<model id>' (NVIDIA NIM API) or a HuggingFace model id."""
    if spec == "mock":
        llm: LLM = MockLLM()
    elif spec.startswith("nim:"):
        llm = NIMChat(spec[4:])
    else:
        llm = HFChat(spec)
    return CachedLLM(llm, cache) if cache else llm
