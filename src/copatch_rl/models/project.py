"""Inference clients for Main (PyTorch 1.7B + LoRA), frozen 8B vLLM, and cloud APIs."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from tokenizers import Tokenizer

from copatch_rl.contracts import MainGeneration

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class ContextLimitError(RuntimeError):
    """Public inputs and the requested generation do not fit the model context window."""


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    prompt_cache_hit_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model returned no model identity")
        if any(
            type(count) is not int or count < 0 for count in (self.input_tokens, self.output_tokens)
        ):
            raise ValueError("Model returned invalid token usage")


@dataclass(frozen=True)
class SampledReply:
    """Main turn reply paired with exact token IDs and untruncated old_logprobs for GRPO."""

    reply: Reply
    generation: MainGeneration


def _messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def format_chat_prompt(tokenizer: object, system: str, user: str) -> str:
    """Format a system+user prompt with Qwen3 thinking explicitly disabled."""
    return tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        _messages(system, user),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


class LocalQwen:
    """Native PyTorch Qwen3-1.7B Main client with optional LoRA toggle and GRPO sampling."""

    def __init__(
        self,
        path: Path,
        device: str = "auto",
        *,
        adapter_path: Path | None = None,
        dtype: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(path).expanduser().resolve(strict=True)
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.base_path = path
        self.adapter_path = (
            Path(adapter_path).expanduser().resolve(strict=True) if adapter_path else None
        )
        self._base_name = str(path)
        self._adapter_name = str(self.adapter_path) if self.adapter_path else None
        self._adapter_enabled = self.adapter_path is not None

        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", **options)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if dtype is not None:
            torch_dtype = getattr(torch, dtype)
        elif self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            torch_dtype = torch.bfloat16
        elif self.device.type == "cpu":
            torch_dtype = torch.float32
        else:
            torch_dtype = torch.float16

        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype, **options)
        if self.adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path, is_trainable=False)
        self.model = model.to(self.device).eval().requires_grad_(False)

    @classmethod
    def from_loaded(
        cls,
        model: object,
        tokenizer: object,
        *,
        name: str,
        base_name: str | None = None,
        adapter_path: Path | None = None,
        adapter_enabled: bool = True,
        has_adapter: bool = True,
    ) -> LocalQwen:
        """Wrap an already-loaded (possibly trainable) model with zero extra VRAM copy."""
        instance = cls.__new__(cls)
        instance.model = model
        instance.tokenizer = tokenizer
        if getattr(instance.tokenizer, "padding_side", None) != "left":
            instance.tokenizer.padding_side = "left"
        if getattr(instance.tokenizer, "pad_token_id", None) is None:
            instance.tokenizer.pad_token = instance.tokenizer.eos_token
        instance.device = model.get_input_embeddings().weight.device  # type: ignore[attr-defined]
        effective_base = base_name or name
        instance.base_path = Path(effective_base)
        instance.adapter_path = (
            Path(adapter_path)
            if adapter_path is not None
            else (Path(name) if has_adapter else None)
        )
        instance._base_name = effective_base
        instance._adapter_name = (
            str(instance.adapter_path) if (has_adapter and instance.adapter_path) else None
        )
        instance._adapter_enabled = bool(adapter_enabled and has_adapter)
        return instance

    @property
    def name(self) -> str:
        if self._adapter_enabled and self._adapter_name is not None:
            return self._adapter_name
        return self._base_name

    def adapter_state(self) -> dict[str, object]:
        """Return truthful identity metadata reflecting the currently active LoRA toggle."""
        return {
            "base_path": str(self.base_path),
            "adapter_path": str(self.adapter_path) if self.adapter_path is not None else None,
            "adapter_enabled": bool(self._adapter_enabled),
            "active_model_id": self.name,
        }

    def set_adapter_enabled(self, enabled: bool) -> None:
        """Hot-toggle unmerged b3_sft_lora for Wave 3 B2 (False) vs B3 (True) evaluation."""
        if self.adapter_path is None:
            if enabled:
                raise ValueError("Cannot enable adapter: LocalQwen was loaded without an adapter")
            return
        self._adapter_enabled = bool(enabled)

    def _format_prompt(self, system: str, user: str) -> str:
        return format_chat_prompt(self.tokenizer, system, user)

    def count_tokens(self, system: str, user: str) -> int:
        """Exact prompt token count using the loaded tokenizer and Qwen3 chat template."""
        prompt_text = self._format_prompt(system, user)
        encoded = self.tokenizer(prompt_text, add_special_tokens=False)
        return len(encoded["input_ids"])

    def _stop_token_ids(self) -> set[int]:
        stop_ids = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(stop_ids, int):
            return {stop_ids}
        if stop_ids:
            return set(stop_ids)
        if self.tokenizer.eos_token_id is not None:
            return {int(self.tokenizer.eos_token_id)}
        return set()

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        return self.reply_many([(system, user)], max_tokens)[0]

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        import contextlib

        import torch

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not prompts:
            return []
        texts = [self._format_prompt(system, user) for system, user in prompts]
        batch = self.tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
        batch = batch.to(self.device)
        prefix_width = batch["input_ids"].shape[1]
        if prefix_width + max_tokens > self.model.config.max_position_embeddings:
            raise ContextLimitError(
                f"{prefix_width} input tokens plus {max_tokens} output tokens exceed "
                f"the {self.model.config.max_position_embeddings}-token context window"
            )

        ctx = (
            self.model.disable_adapter()
            if (self.adapter_path is not None and not self._adapter_enabled)
            else contextlib.nullcontext()
        )
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode(), ctx:
                sequences = self.model.generate(
                    **batch,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
        finally:
            self.model.train(was_training)
        stops = self._stop_token_ids()
        replies = []
        active_name = self.name
        for input_count, tokens in zip(
            batch["attention_mask"].sum(dim=1).tolist(),
            sequences[:, prefix_width:].tolist(),
            strict=True,
        ):
            length = next((i + 1 for i, token in enumerate(tokens) if token in stops), len(tokens))
            text = self.tokenizer.decode(tokens[:length], skip_special_tokens=True)
            replies.append(Reply(text, active_name, input_count, length))
        return replies

    def sample_for_grpo(
        self,
        system: str,
        user: str,
        *,
        turn: Literal[1, 2, 3],
        max_tokens: int,
        temperature: float = 1.0,
        generator: object | None = None,
    ) -> SampledReply:
        """Sample one Main turn with full-vocab untruncated distribution (top_p=1.0, top_k=0)."""
        import contextlib

        import torch

        from copatch_rl.training.grpo_adapter import sample_main_turn

        prompt_text = self._format_prompt(system, user)
        encoded = self.tokenizer(prompt_text, add_special_tokens=False)
        input_ids = tuple(int(tok) for tok in encoded["input_ids"])
        if len(input_ids) + max_tokens > self.model.config.max_position_embeddings:
            raise ContextLimitError(
                f"{len(input_ids)} input tokens plus {max_tokens} output tokens exceed "
                f"the {self.model.config.max_position_embeddings}-token context window"
            )
        ctx = (
            self.model.disable_adapter()
            if self.adapter_path is not None and not self._adapter_enabled
            else contextlib.nullcontext()
        )
        with ctx:
            generation = sample_main_turn(
                self.model,
                input_ids,
                turn=turn,
                max_tokens=max_tokens,
                temperature=temperature,
                generator=generator if isinstance(generator, torch.Generator) else None,
                stop_ids=self._stop_token_ids(),
            )
        text = self.tokenizer.decode(generation.generated_ids, skip_special_tokens=True)
        return SampledReply(
            reply=Reply(text, self.name, len(input_ids), len(generation.generated_ids)),
            generation=generation,
        )


class _ChatAPI:
    """Shared OpenAI-compatible Chat Completions transport (HTTPS remote or HTTP loopback)."""

    def __init__(
        self,
        base_url: str,
        key: str | None,
        model: str,
        *,
        allow_loopback_http: bool = False,
        timeout: int = 120,
    ) -> None:
        url = urlsplit(base_url)
        valid_scheme = url.scheme == "https" or (
            allow_loopback_http and url.scheme == "http" and url.hostname in _LOOPBACK_HOSTS
        )
        if (
            not valid_scheme
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "API base URL must use HTTPS (or HTTP on localhost for vLLM) "
                "without credentials, query, or fragment"
            )
        if not model or (key is not None and ("\r" in key or "\n" in key)):
            raise ValueError("A model name and valid API credential are required")
        if not allow_loopback_http and not key:
            raise ValueError("A nonempty API credential is required for remote HTTPS endpoints")
        self.name = model
        self._scheme = url.scheme
        self._key = key
        self._host = url.netloc
        self._api_path = url.path.rstrip("/")
        self._timeout = timeout

    def _payload(self, system: str, user: str, max_tokens: int) -> dict:
        return {
            "model": self.name,
            "messages": _messages(system, user),
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 1.0,
        }

    def _connect(self) -> http.client.HTTPConnection:
        if self._scheme == "http":
            return http.client.HTTPConnection(self._host, timeout=self._timeout)
        return http.client.HTTPSConnection(self._host, timeout=self._timeout)

    def _post_json(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        connection = self._connect()
        try:
            connection.request(
                "POST",
                path,
                body=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            response = connection.getresponse()
            if response.status != 200:
                if response.status == 400:
                    detail = response.read(8192).lower()
                    if b"context_length_exceeded" in detail or b"maximum context length" in detail:
                        raise ContextLimitError(
                            f"{self._host} rejected the request's context length"
                        )
                raise RuntimeError(f"{self._host} returned HTTP {response.status}")
            body = response.read(8 * 1024 * 1024 + 1)
            if len(body) > 8 * 1024 * 1024:
                raise ValueError("oversized response")
            result = json.loads(body)
            if not isinstance(result, dict):
                raise ValueError("expected a JSON object")
            return result
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Could not reach {self._host}") from exc
        except ValueError:
            raise RuntimeError(f"{self._host} returned an invalid JSON response") from None
        finally:
            connection.close()

    def reply(self, system: str, user: str, max_tokens: int) -> Reply:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        result = self._post_json(
            self._api_path + "/chat/completions", self._payload(system, user, max_tokens)
        )
        try:
            content = result["choices"][0]["message"]["content"]
            usage = result["usage"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty completion")
            return Reply(
                content,
                result["model"],
                usage["prompt_tokens"],
                usage["completion_tokens"],
                usage.get("prompt_cache_hit_tokens"),
            )
        except (KeyError, IndexError, TypeError, ValueError):
            raise RuntimeError(
                f"{self._host} returned an invalid completion or usage record"
            ) from None

    def reply_many(self, prompts: list[tuple[str, str]], max_tokens: int) -> list[Reply]:
        if not prompts:
            return []
        with ThreadPoolExecutor(max_workers=min(len(prompts), 4)) as pool:
            futures = [
                pool.submit(self.reply, system, user, max_tokens) for system, user in prompts
            ]
            return [future.result() for future in futures]


class VLLMClient(_ChatAPI):
    """Frozen Qwen worker client hosted by local/remote vLLM (deterministic T=0)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3-8B-AWQ",
        api_key: str | None = "EMPTY",
        *,
        timeout: int = 180,
    ) -> None:
        super().__init__(base_url, api_key, model, allow_loopback_http=True, timeout=timeout)

    def _payload(self, system: str, user: str, max_tokens: int) -> dict:
        return {
            **super()._payload(system, user, max_tokens),
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def count_tokens(self, system: str, user: str) -> int:
        """Use the serving worker's tokenizer and the same chat template as generation."""
        payload = {
            "model": self.name,
            "messages": _messages(system, user),
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        count = self._post_json(self._api_path.removesuffix("/v1") + "/tokenize", payload).get(
            "count"
        )
        if type(count) is not int or count < 1:
            raise RuntimeError("vLLM /tokenize returned an invalid prompt token count")
        return count

    @classmethod
    def from_env(cls) -> VLLMClient:
        return cls(
            base_url=os.environ.get("COPATCH_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=os.environ.get("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ"),
            api_key=os.environ.get("COPATCH_VLLM_API_KEY", "EMPTY"),
        )


class CompatibleAPI(_ChatAPI):
    @classmethod
    def from_env(cls) -> CompatibleAPI:
        try:
            return cls(
                os.environ["COPATCH_API_BASE_URL"],
                os.environ["COPATCH_API_KEY"],
                os.environ["COPATCH_API_MODEL"],
            )
        except KeyError as exc:
            raise ValueError(f"{exc.args[0]} is required for the configured API") from None


class DeepSeek(_ChatAPI):
    def __init__(self, *, json_output: bool = False) -> None:
        self.json_output = json_output
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("DEEPSEEK_API_KEY is required for DeepSeek")
        super().__init__(
            "https://api.deepseek.com",
            key,
            os.environ.get("DEEPSEEK_MODEL") or "deepseek-flash",
        )

        self._tokenizer = None
        if self.name == "deepseek-flash" and json_output:
            path = Path(
                os.environ.get("COPATCH_DEEPSEEK_TOKENIZER")
                or Path.home() / ".cache/copatch/deepseek_v4_tokenizer/tokenizer.json"
            )
            if path.is_file():
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != (
                    "89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614"
                ):
                    raise ValueError(f"Unexpected official DeepSeek V4 tokenizer checksum: {path}")
                self._tokenizer = Tokenizer.from_buffer(data)
            else:
                warnings.warn(f"DeepSeek tokenizer missing at {path}; reserving UTF-8 bytes.")

    def count_tokens(self, system: str, user: str) -> int:
        if self._tokenizer is None:
            return len(system.encode()) + len(user.encode()) + 32
        # The official tokenizer excludes chat/JSON framing (27–28 on the reference traces).
        return 32 + sum(
            len(self._tokenizer.encode(text, add_special_tokens=False).ids)
            for text in (system, user)
        )

    def _payload(self, system: str, user: str, max_tokens: int) -> dict:
        payload = super()._payload(system, user, max_tokens)
        payload["thinking"] = {"type": "disabled"}
        if self.json_output:
            payload["response_format"] = {"type": "json_object"}
        return payload
