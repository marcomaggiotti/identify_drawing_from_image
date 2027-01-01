"""Concrete VLM backends.

Cloud SDKs are optional extras and only imported when a backend is used:
``pip install drawing-identifier[anthropic]`` / ``[openai]`` / ``[gemini]`` / ``[hf]``.
Ollama is spoken to over plain HTTP, so it needs nothing extra.
"""

from __future__ import annotations

import io
import json
import logging
import time
from typing import Any, Callable

import requests
from PIL import Image

from ..config import VLMProfile
from .base import VLMBackend, VLMError, VLMResponse, encode_image

log = logging.getLogger(__name__)


def _missing(pkg: str, extra: str) -> VLMError:
    return VLMError(f"Python package '{pkg}' is required for this VLM: pip install 'drawing-identifier[{extra}]'")


# --------------------------------------------------------------------------- Anthropic
class AnthropicBackend(VLMBackend):
    provider = "anthropic"

    def __init__(self, profile: VLMProfile, name: str | None = None):
        super().__init__(profile, name)
        self._client = None

    def is_available(self) -> tuple[bool, str]:
        """Ready when an Anthropic API key is set and the anthropic package is installed."""
        if not self.api_key("ANTHROPIC_API_KEY"):
            return False, f"missing API key (${self.profile.api_key_env or 'ANTHROPIC_API_KEY'})"
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "pip install anthropic"
        return True, "ok"

    def _get_client(self):
        """Create the Anthropic client once, with the profile's key, timeout and optional base URL."""
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise _missing("anthropic", "anthropic") from e
            kwargs: dict[str, Any] = {"api_key": self.api_key("ANTHROPIC_API_KEY"), "timeout": self.profile.timeout}
            if self.profile.base_url:
                kwargs["base_url"] = self.profile.base_url
            self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Send the images and prompt to Claude as one user message and return its text and token counts."""
        content: list[dict[str, Any]] = []
        for im in images:
            data, media = encode_image(im)
            content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        content.append({"type": "text", "text": prompt})
        kwargs: dict[str, Any] = {
            "model": self.profile.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if system:
            kwargs["system"] = system
        if self.profile.temperature is not None:
            kwargs["temperature"] = self.profile.temperature
        kwargs.update(self.profile.extra.get("request", {}))
        msg = self._get_client().messages.create(**kwargs)
        text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
        usage = {}
        if getattr(msg, "usage", None) is not None:
            usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
        return VLMResponse(text=text, usage=usage, raw=msg)


# --------------------------------------------------------------------------- OpenAI
class OpenAIBackend(VLMBackend):
    """OpenAI, and any OpenAI-compatible server (vLLM, LM Studio, llama.cpp, OpenRouter...)."""

    provider = "openai"

    def __init__(self, profile: VLMProfile, name: str | None = None, compatible: bool = False):
        """``compatible`` marks a local OpenAI-style server (vLLM, LM Studio, llama.cpp) rather than OpenAI itself."""
        super().__init__(profile, name)
        self.compatible = compatible
        self._client = None
        self._no_json_mode = False

    def is_available(self) -> tuple[bool, str]:
        """Ready when the openai package is installed and, for OpenAI, a key is set; for a compatible server,
        when it answers on its /models endpoint."""
        try:
            import openai  # noqa: F401
        except ImportError:
            return False, "pip install openai"
        if self.compatible:
            if not self.profile.base_url:
                return False, "base_url required for an OpenAI-compatible server"
            try:
                r = requests.get(self.profile.base_url.rstrip("/") + "/models", timeout=2,
                                 headers={"Authorization": f"Bearer {self.api_key() or 'none'}"})
                if r.status_code >= 500:
                    return False, f"server error {r.status_code}"
            except Exception as e:  # pragma: no cover - network dependent
                return False, f"server not reachable: {e.__class__.__name__}"
            return True, "ok"
        if not self.api_key("OPENAI_API_KEY"):
            return False, f"missing API key (${self.profile.api_key_env or 'OPENAI_API_KEY'})"
        return True, "ok"

    def _get_client(self):
        """Create the OpenAI client once; compatible servers get a dummy key when none is set."""
        if self._client is None:
            try:
                import openai
            except ImportError as e:
                raise _missing("openai", "openai") from e
            key = self.api_key(None if self.compatible else "OPENAI_API_KEY") or ("none" if self.compatible else None)
            kwargs: dict[str, Any] = {"api_key": key, "timeout": self.profile.timeout}
            if self.profile.base_url:
                kwargs["base_url"] = self.profile.base_url
            self._client = openai.OpenAI(**kwargs)
        return self._client

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """One chat completion with the images attached; JSON mode when the server supports it."""
        kwargs = self._request(prompt, images, system, max_tokens, json_mode)
        resp = self._create(kwargs)
        text = resp.choices[0].message.content or ""
        usage = {}
        if getattr(resp, "usage", None) is not None:
            usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        return VLMResponse(text=text, usage=usage, raw=resp)

    def _request(self, prompt, images, system, max_tokens, json_mode) -> dict[str, Any]:
        """The ``chat.completions.create`` arguments: messages, token limit, temperature, JSON mode."""
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for im in images:
            data, media = encode_image(im)
            content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        kwargs: dict[str, Any] = {"model": self.profile.model, "messages": messages}
        if self._is_reasoning_model():
            # hidden reasoning tokens count against max_completion_tokens: keep effort low and leave headroom
            kwargs["reasoning_effort"] = self.profile.extra.get("reasoning_effort", "minimal")
            max_tokens = max(max_tokens, int(self.profile.extra.get("min_completion_tokens", 4096)))
        # api.openai.com uses max_completion_tokens; most compatible servers still use max_tokens
        kwargs["max_tokens" if self.compatible else "max_completion_tokens"] = max_tokens
        if self.profile.temperature is not None:
            kwargs["temperature"] = self.profile.temperature
        if json_mode and self.profile.extra.get("json_mode", True) and not self._no_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        kwargs.update(self.profile.extra.get("request", {}))
        return kwargs

    def _is_reasoning_model(self) -> bool:
        """OpenAI's reasoning models (gpt-5, o1, o3, o4), which spend hidden tokens thinking."""
        return not self.compatible and self.profile.model.startswith(("gpt-5", "o1", "o3", "o4"))

    def _create(self, kwargs: dict[str, Any]):
        """Send the request; a server that rejects JSON mode is asked again without it (and remembered)."""
        try:
            return self._get_client().chat.completions.create(**kwargs)
        except Exception as e:
            if "response_format" in kwargs and "response_format" in str(e):
                self._no_json_mode = True
                kwargs.pop("response_format")
                return self._get_client().chat.completions.create(**kwargs)
            raise


# --------------------------------------------------------------------------- Gemini
class GeminiBackend(VLMBackend):
    provider = "gemini"

    def __init__(self, profile: VLMProfile, name: str | None = None):
        super().__init__(profile, name)
        self._client = None

    def _key(self) -> str | None:
        """The Gemini API key ($GEMINI_API_KEY, or $GOOGLE_API_KEY)."""
        import os

        return self.api_key("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def is_available(self) -> tuple[bool, str]:
        """Ready when a Gemini or Google API key is set and the google-genai package is installed."""
        if not self._key():
            return False, "missing API key ($GEMINI_API_KEY or $GOOGLE_API_KEY)"
        try:
            from google import genai  # noqa: F401
        except ImportError:
            return False, "pip install google-genai"
        return True, "ok"

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Send the images (as PNG) and prompt to Gemini and return its text and token counts."""
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:
            raise _missing("google-genai", "gemini") from e
        if self._client is None:
            self._client = genai.Client(api_key=self._key())
        parts: list[Any] = []
        for im in images:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
        parts.append(prompt)
        cfg: dict[str, Any] = {"max_output_tokens": max_tokens}
        if "2.5" in self.profile.model or "thinking" in self.profile.model:
            # thinking tokens count against max_output_tokens; small answers need no thinking budget
            budget = self.profile.extra.get("thinking_budget", 0 if "flash" in self.profile.model else 128)
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=int(budget))
            cfg["max_output_tokens"] = max_tokens + int(budget)
        if system:
            cfg["system_instruction"] = system
        if self.profile.temperature is not None:
            cfg["temperature"] = self.profile.temperature
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        resp = self._client.models.generate_content(
            model=self.profile.model, contents=parts, config=types.GenerateContentConfig(**cfg)
        )
        return VLMResponse(text=resp.text or "", raw=resp)


# --------------------------------------------------------------------------- Ollama
class OllamaBackend(VLMBackend):
    """Local models served by Ollama (qwen2.5vl, llama3.2-vision, llava, gemma3, minicpm-v...)."""

    provider = "ollama"

    @property
    def base_url(self) -> str:
        return (self.profile.base_url or "http://localhost:11434").rstrip("/")

    def is_available(self) -> tuple[bool, str]:
        """Ready when the Ollama server answers and the model has been pulled; otherwise says what to run."""
        try:
            r = requests.get(self.base_url + "/api/tags", timeout=2)
            r.raise_for_status()
        except Exception as e:
            return False, f"ollama not reachable at {self.base_url} ({e.__class__.__name__})"
        names = {m.get("name", "") for m in r.json().get("models", [])}
        model = self.profile.model
        if model not in names and f"{model}:latest" not in names:
            return False, f"model not pulled: ollama pull {model}"
        return True, "ok"

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Send the prompt and images to Ollama's chat endpoint (JSON format when asked) and return its text and
        token counts."""
        msgs: list[dict[str, Any]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt, "images": [encode_image(im)[0] for im in images]})
        options: dict[str, Any] = {"num_predict": max_tokens}
        options["temperature"] = 0.0 if self.profile.temperature is None else self.profile.temperature
        options.update(self.profile.extra.get("options", {}))
        payload: dict[str, Any] = {"model": self.profile.model, "messages": msgs, "stream": False, "options": options}
        if json_mode:
            payload["format"] = "json"
        r = requests.post(self.base_url + "/api/chat", json=payload, timeout=self.profile.timeout)
        if r.status_code != 200:
            raise VLMError(f"ollama error {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage = {"input_tokens": data.get("prompt_eval_count"), "output_tokens": data.get("eval_count")}
        return VLMResponse(text=data.get("message", {}).get("content", ""), usage=usage, raw=data)


# --------------------------------------------------------------------------- HuggingFace
class HuggingFaceBackend(VLMBackend):
    """Local transformers model (Qwen2.5-VL, Qwen3-VL, Gemma 3, SmolVLM, Idefics3...).

    ``extra`` keys: ``device_map`` (default "auto"), ``dtype`` ("auto"|"bfloat16"|"float16"|"float32"),
    ``adapter_path`` (a PEFT LoRA produced by ``drawid finetune-vlm``), ``trust_remote_code``,
    ``keep_loaded`` (stay in memory beside other local models; off by default).

    Only one local model is kept in GPU memory at a time: loading one unloads the others. Two
    models side by side (Qwen2.5-VL 3B and SmolVLM need about 12 GB) do not fit on most GPUs,
    and accelerate then moves part of a model to the CPU ("offloaded to the cpu"), which makes
    every answer slow. Loading a model again from disk takes seconds; the agents ask one model
    about everything before the next, so it happens once per model and analysis.
    """

    provider = "hf"

    def __init__(self, profile: VLMProfile, name: str | None = None):
        """The model and processor are loaded on first use, not here."""
        super().__init__(profile, name)
        self._model = None
        self._processor = None

    def is_available(self) -> tuple[bool, str]:
        """Ready when torch and transformers are installed and any fine-tuned adapter folder exists; says when
        the model still has to be downloaded."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False, "pip install 'drawing-identifier[hf]'"
        adapter = self.profile.extra.get("adapter_path")
        if adapter and not __import__("os").path.isdir(adapter):
            return False, f"adapter not found: {adapter} (drawid finetune-vlm)"
        if not hf_cached(self.profile.model):
            return True, "downloads on first use"
        return True, "ok"

    @property
    def needs_download(self) -> bool:
        return not hf_cached(self.profile.model)

    def auto_usable(self) -> tuple[bool, str]:
        """Whether ``auto`` may pick this model without being asked.

        An in-process model is only worth it with a GPU and the weights already on disk:
        on a CPU transformers takes minutes per answer, and a first use downloads
        several GB. Picking it explicitly still works; ``auto_on_cpu: true`` in the
        profile lets ``auto`` use it on a CPU too.
        """
        ok, why = self.is_available()
        if not ok:
            return ok, why
        if self.needs_download:
            return False, "weights not downloaded yet (select it explicitly to download)"
        if not self.profile.extra.get("auto_on_cpu") and not has_gpu():
            return False, "no GPU: too slow for auto (use Ollama, or select it explicitly)"
        return True, "ok"

    def _compile_kwargs(self) -> dict[str, Any]:
        """Keep transformers from compiling the model when Triton is missing.

        On a GPU, ``generate`` compiles the model's forward pass with ``torch.compile`` by itself
        when the model's settings ask for a static cache. Its compiler needs Triton, which has no
        Windows build, so that fails with "No module named 'triton'". Without Triton the model
        runs uncompiled: same answers, only without that extra speed-up. ``extra.compile: true``
        or ``false`` forces the choice.
        """
        if self._compiles():
            return {}
        from transformers import GenerationConfig

        return {"disable_compile": True} if hasattr(GenerationConfig(), "disable_compile") else {}

    def _compiles(self) -> bool:
        """Whether the model may be compiled: ``extra.compile`` when set, else only with Triton installed."""
        if getattr(self, "_eager", False):
            return False
        want = self.profile.extra.get("compile")
        return triton_available() if want is None else bool(want)

    def _weights_key(self) -> tuple:
        """What makes two backends' weights the same: the model, its adapter, dtype and placement."""
        ex = self.profile.extra
        return (self.profile.model, ex.get("adapter_path"), str(ex.get("dtype", "auto")), str(ex.get("device_map", "auto")))

    def _load(self):
        """Load the processor and the model once per process, with the profile's LoRA adapter when it names one.

        The weights are shared by every backend of the same model (:data:`_SHARED`): a new analysis
        (a re-run, a diagram re-processed alone) builds new backends, and loading a second copy
        would fill the GPU; on Windows the driver then spills into system memory without an error
        and every answer takes many minutes."""
        if self._model is not None:
            return
        shared = _SHARED.get(self._weights_key())
        loaded_now = shared is None
        if loaded_now:
            shared = _SHARED[self._weights_key()] = self._load_weights()
        self._processor, self._model = shared
        if self not in _RESIDENT:
            _RESIDENT.append(self)
        if loaded_now:
            log.warning("%s", self.placement())

    def _load_weights(self):
        """Read the processor and the model from disk (or the Hub cache) onto the GPU or CPU, with
        the profile's LoRA adapter; first unloads the other local models unless ``keep_loaded``."""
        try:
            import torch
            import transformers
            from transformers import AutoProcessor
        except ImportError as e:
            raise _missing("transformers", "hf") from e
        ex = self.profile.extra
        dtype_name = ex.get("dtype", "auto")
        dtype = dtype_name if dtype_name == "auto" else getattr(torch, dtype_name)
        trc = bool(ex.get("trust_remote_code", False))
        model_cls = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq")
        log.info("loading %s (this can take a while)", self.profile.model)
        self._prepare_runtime()
        processor = AutoProcessor.from_pretrained(self.profile.model, trust_remote_code=trc)
        if not ex.get("keep_loaded"):
            _unload_other_local_models(self)
        model = model_cls.from_pretrained(self.profile.model, torch_dtype=dtype, device_map=ex.get("device_map", "auto"), trust_remote_code=trc)
        if ex.get("adapter_path"):
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, ex["adapter_path"])
        model.eval()
        return processor, model

    def placement(self) -> str:
        """Where the loaded model runs: the GPU's name and memory, and any part moved to the CPU or disk."""
        import torch

        where = sorted({str(v) for v in (getattr(self._model, "hf_device_map", None) or {}).values()})
        offloaded = [w for w in where if w in ("cpu", "disk")]
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gpu = f"GPU {torch.cuda.get_device_name(0)} ({(total - free) / 2**30:.1f} of {total / 2**30:.1f} GB in use)"
        else:
            gpu = "no CUDA GPU visible to PyTorch"
        msg = f"{self.name} loaded: {gpu}"
        if offloaded:
            msg += (f"; part of the model is on the {' and '.join(offloaded)} because the GPU memory is full: answers will be slow."
                    " Close other programs using the GPU, or use a smaller model / Ollama")
        return msg

    def unload(self) -> None:
        """Free the model's memory (GPU included); it loads again on its next use."""
        if self._model is None:
            return
        import gc

        key = self._weights_key()
        _SHARED.pop(key, None)
        for other in [b for b in _RESIDENT if b._weights_key() == key]:  # every backend sharing the weights lets go
            other._model, other._processor = None, None
            _RESIDENT.remove(other)
        self._model, self._processor = None, None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        log.info("%s unloaded to make room for another local model", self.name)

    def _prepare_runtime(self) -> None:
        """Switch hub kernels and compilation off when they cannot work, and warn when the model runs on the CPU."""
        safe_hf_runtime()  # without Triton: no hub kernels, no compilation
        if not self._compiles():
            disable_torch_compile()  # any torch.compile on the way (a model's own code, a library) runs uncompiled
        if not has_gpu():
            log.warning(
                "%s runs on the CPU: expect minutes per answer. Ollama (qwen2.5vl:3b) is much faster on a CPU.",
                self.profile.model,
            )

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Generate; when something still asks for the missing Triton, reload the model without it and retry once."""
        try:
            return self._generate_once(prompt, images, system, max_tokens)
        except Exception as e:
            if not is_triton_error(e) or getattr(self, "_eager", False):
                raise
            # something still asked for Triton (a hub kernel or a compile, while loading or generating):
            # load the model again in plain PyTorch and log where the request came from
            log.warning("%s: Triton is missing, reloading the model without kernels or compilation (asked for here):", self.name, exc_info=True)
            self._eager = True
            self._without_triton()
            return self._generate_once(prompt, images, system, max_tokens)

    def _without_triton(self) -> None:
        """Turn hub kernels and compilation off for good and drop the loaded model, so it loads in plain PyTorch."""
        import os

        os.environ["USE_HUB_KERNELS"] = "NO"
        disable_torch_compile()
        self._model = None

    def _generate_once(self, prompt, images, system, max_tokens):
        """One greedy generation from the chat template with the images; only the new tokens are decoded."""
        import torch

        self._load()
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        proc = self._processor
        text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = proc(text=[text], images=images or None, return_tensors="pt").to(self._model.device)
        limit = _StopOrTimeLimit(self.profile.timeout if has_gpu() else max(self.profile.timeout, CPU_TIMEOUT))
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, **limit.generate_kwargs(),
                                       **self._compile_kwargs())
        gen = out[:, inputs["input_ids"].shape[1] :]
        limit.raise_if_cut(self.name, int(gen.shape[1]))
        answer = proc.batch_decode(gen, skip_special_tokens=True)[0]
        return VLMResponse(text=answer, usage={"output_tokens": int(gen.shape[1])})


CPU_TIMEOUT = 900.0  # s: a local model on the CPU is slow by nature, it gets at least this long per answer


class _StopOrTimeLimit:
    """Ends a local generation early when the Stop button is pressed or it runs past the profile's
    ``timeout`` (seconds): transformers checks it after every new token, so the app never waits on
    a model that is stuck or far too slow (e.g. spilled out of the GPU's memory)."""

    def __init__(self, seconds: float | None):
        """Start the clock now; ``seconds`` empty or 0 means no time limit."""
        from .. import progress

        self.t0, self.seconds, self.reason = time.time(), float(seconds or 0), ""
        self._event = progress.stop_event()  # this analysis's Stop button (None outside one)

    def generate_kwargs(self) -> dict:
        """``stopping_criteria`` for ``model.generate`` (nothing when transformers cannot build it)."""
        try:
            return {"stopping_criteria": self.criteria()}
        except ImportError:  # transformers without PyTorch (never the case when a model is loaded)
            return {}

    def criteria(self):
        """The transformers ``StoppingCriteriaList`` that asks :meth:`cut` after every token."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        limit = self

        class _Criterion(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                """True ends the generation."""
                return limit.cut()

        return StoppingCriteriaList([_Criterion()])

    def cut(self) -> bool:
        """Whether to end the generation now (and why, in ``reason``)."""
        if self._event is not None and self._event.is_set():
            self.reason = "stop"
        elif self.seconds and time.time() - self.t0 > self.seconds:
            self.reason = "time"
        return bool(self.reason)

    def raise_if_cut(self, name: str, tokens: int) -> None:
        """After the generation: Stopped when the person stopped it, an error when it ran out of time."""
        from .. import progress

        if self.reason == "stop":
            raise progress.Stopped("stopped on request")
        if self.reason == "time":
            raise VLMError(
                f"{name} took longer than {self.seconds:.0f}s ({tokens} tokens written) and was cut off. On a GPU this "
                "usually means its memory is full and the model spilled into the computer's memory: close other "
                "programs using the GPU, or raise the profile's timeout."
            )


# --------------------------------------------------------------------------- LangChain
class LangChainBackend(VLMBackend):
    """Any chat model LangChain can build, e.g. ``langchain:bedrock_converse:anthropic.claude-...``,
    ``langchain:mistralai:pixtral-large-latest``, ``langchain:groq:meta-llama/llama-4-scout-17b-16e-instruct``.

    Why LangChain here: ``init_chat_model("provider:model")`` reaches dozens of providers
    (AWS Bedrock, Azure, Vertex, Mistral, Groq, Together, Fireworks, ...) through one
    interface and one image format, so one adapter replaces a backend per provider. The
    main providers keep their own backends above: they need no extra package, and they handle
    each API's image limits, JSON mode and token accounting directly.

    ``model`` is ``"<langchain provider>:<model name>"``; ``base_url`` and ``extra.kwargs`` are passed to
    ``init_chat_model``; the provider's own package must be installed (e.g. ``langchain-aws``).
    """

    provider = "langchain"

    def __init__(self, profile: VLMProfile, name: str | None = None, chat_model: Any = None):
        super().__init__(profile, name)
        self._chat = chat_model  # tests / callers can pass a ready LangChain chat model

    def is_available(self) -> tuple[bool, str]:
        """Ready when the LangChain chat model for this profile can be built (package installed, key set)."""
        if self._chat is not None:
            return True, "ok"
        try:
            self._get_chat()
        except ImportError as e:
            return False, f"{e} (pip install 'drawing-identifier[langchain]' and the provider's langchain package)"
        except Exception as e:  # missing key, unknown provider...
            return False, f"{e.__class__.__name__}: {str(e)[:120]}"
        return True, "ok"

    def _get_chat(self):
        """The LangChain chat model, built once from the profile."""
        if self._chat is None:
            from langchain.chat_models import init_chat_model

            kwargs: dict[str, Any] = {"max_tokens": self.profile.max_tokens, **self.profile.extra.get("kwargs", {})}
            if self.profile.base_url:
                kwargs["base_url"] = self.profile.base_url
            key = self.api_key()
            if key:
                kwargs.setdefault("api_key", key)
            self._chat = init_chat_model(self.profile.model, **kwargs)
        return self._chat

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Send the prompt and images through LangChain's provider-neutral message format and return the text."""
        from langchain_core.messages import HumanMessage, SystemMessage

        content: list[dict[str, Any]] = []
        for im in images:
            data, media = encode_image(im)
            content.append({"type": "image", "base64": data, "mime_type": media})  # LangChain's provider-neutral image block
        content.append({"type": "text", "text": prompt})
        messages: list[Any] = [SystemMessage(content=system)] if system else []
        messages.append(HumanMessage(content=content))
        msg = self._get_chat().invoke(messages)
        text = msg.content if isinstance(msg.content, str) else "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in msg.content
        )
        usage = dict(getattr(msg, "usage_metadata", None) or {})
        return VLMResponse(text=text, usage={"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")})


# --------------------------------------------------------------------------- Mock
class MockBackend(VLMBackend):
    """Offline backend for tests and dry runs.

    Pass ``responder(prompt, images) -> str|dict`` to script answers; by default it answers ``{}``.
    """

    provider = "mock"

    def __init__(self, profile: VLMProfile, name: str | None = None, responder: Callable | None = None):
        """``responder(prompt, images)`` scripts the answers; every call is recorded in ``history``."""
        super().__init__(profile, name)
        self.responder = responder
        self.history: list[dict[str, Any]] = []

    def _generate(self, prompt, images, system, max_tokens, json_mode):
        """Record the call and return the scripted answer (``{}`` without a responder); dicts and lists are sent
        as JSON."""
        self.history.append({"prompt": prompt, "n_images": len(images), "system": system})
        if self.responder is None:
            ans: Any = "{}"
        else:
            ans = self.responder(prompt, images)
        if not isinstance(ans, str):
            ans = json.dumps(ans)
        return VLMResponse(text=ans)


def triton_available() -> bool:
    """True when the Triton compiler (used by torch.compile on GPUs) can be imported; never on plain Windows.

    Imported for real, not only looked up: a broken or partial install must count as missing.
    """
    global _TRITON
    if _TRITON is None:
        try:
            import triton  # noqa: F401

            _TRITON = True
        except Exception:
            _TRITON = False
    return _TRITON


_TRITON: bool | None = None


def safe_hf_runtime() -> None:
    """Make transformers run without Triton when Triton is missing (always on Windows).

    Two things in transformers need Triton, and either one fails a VLM with
    "No module named 'triton'" on a Windows GPU:

    * **hub kernels**: transformers 5 replaces some layers of the model with faster
      kernels downloaded from the Hugging Face Hub (Qwen2.5-VL's RMSNorm and rotary embedding,
      for example), and those kernels are written in Triton. ``USE_HUB_KERNELS=NO`` keeps
      the model's own PyTorch layers;
    * **compilation**: ``torch.compile`` (see :func:`disable_torch_compile`).

    The answers are the same, only without those speed-ups. Call it before loading a model.
    """
    import os

    if triton_available():
        return
    os.environ["USE_HUB_KERNELS"] = "NO"
    disable_torch_compile()


def disable_torch_compile() -> None:
    """Turn every ``torch.compile`` in this process into plain (eager) execution.

    Whatever asks for a compile (transformers' generate, a model's own code, a library), nothing
    reaches the Triton compiler: the code just runs uncompiled. Used when Triton is missing.
    """
    import os

    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    try:
        import torch._dynamo

        cfg = torch._dynamo.config
        if hasattr(cfg, "disable"):
            cfg.disable = True
        cfg.suppress_errors = True
        torch._dynamo.reset()
    except Exception:  # torch missing or an old version: nothing to disable
        pass


def is_triton_error(e: BaseException) -> bool:
    """The failure comes from a missing Triton (anywhere in the exception chain)."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if getattr(e, "name", None) == "triton" or "triton" in str(e).lower():
            return True
        e = e.__cause__ or e.__context__
    return False


_RESIDENT: list[HuggingFaceBackend] = []  # backends holding loaded local weights, oldest first
_SHARED: dict[tuple, tuple[Any, Any]] = {}  # loaded (processor, model) by HuggingFaceBackend._weights_key()


def _unload_other_local_models(keep: HuggingFaceBackend) -> None:
    """Unload every loaded local model except ``keep`` (and those asked to stay with ``keep_loaded``)."""
    for other in list(_RESIDENT):
        if other._weights_key() != keep._weights_key() and not other.profile.extra.get("keep_loaded") and other._model is not None:
            other.unload()


def has_gpu() -> bool:
    """True when torch sees a CUDA or Apple MPS device."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
        mps = getattr(torch.backends, "mps", None)
        return bool(mps and mps.is_available())
    except Exception:
        return False


def hf_cached(model: str) -> bool:
    """True when ``model`` is a local folder or already in the Hugging Face cache."""
    import os

    if os.path.isdir(model):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(model, "config.json")
        return isinstance(hit, str)
    except Exception:
        return False


def blank_image(w: int = 8, h: int = 8) -> Image.Image:
    return Image.new("RGB", (w, h), "white")
