"""Local causal-LM adapter with explicit sampling and no network loading.

Main emits one plain JSON object: {"tool_name": ..., "arguments": {...}}.
This format must pass the selected model's asset preflight before formal use.
Each call starts from its complete token prefix and uses no persistent KV cache.
Old log-probabilities describe the *actual behavior distribution*: temperature
and nucleus filtering for sampling, or a point mass for greedy decoding. A
trainer must use that same convention; greedy traces are not GRPO rollouts.
"""

import hashlib
import json
import math
import stat
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from copatch_rl.contracts import (
    ErrorCode,
    MainGeneration,
    Message,
    ModelResponse,
    Role,
    RunConfig,
    TokenUsage,
    ToolName,
    TraceContext,
)
from copatch_rl.models.base import (
    ModelCallError,
    check_limits,
    optional_action,
    public_messages,
    tool_schemas,
)


def local_asset_hash(path: Path) -> str:
    """Deterministic file/tree digest, matching A's registered asset hash format."""
    mode = path.lstat().st_mode
    if stat.S_ISREG(mode):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    if not stat.S_ISDIR(mode):
        raise ValueError("local assets must contain only regular files and directories")
    entries = sorted(path.rglob("*"))
    digest = hashlib.sha256()
    count = 0
    for entry in entries:
        mode = entry.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError("local assets must contain only regular files and directories")
        digest.update(entry.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        with entry.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
        count += 1
    if not count:
        raise ValueError("local asset directory is empty")
    return digest.hexdigest()


@dataclass(frozen=True)
class LocalConfig:
    model_id: str
    revision: str
    role_group: Literal["main", "sub"] = "sub"
    model_path: Path | str | None = None
    adapter_path: Path | str | None = None
    device: str = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    max_new_tokens: int = 1024
    max_context_tokens: int = 32768
    timeout: float = 120
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        if (
            not self.model_id
            or not self.revision
            or self.revision.lower() in {"main", "latest", "tbd"}
        ):
            raise ValueError("An explicit model identity and pinned revision are required")
        if self.role_group not in {"main", "sub"}:
            raise ValueError("role_group must be main or sub")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported local model dtype")
        if self.role_group == "sub" and self.adapter_path is not None:
            raise ValueError("Frozen Sub models must not load the Main adapter")
        check_limits(self.max_new_tokens, self.timeout)
        if type(self.max_context_tokens) is not int or self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def behavior_logprobs(logits: Any, temperature: float, top_p: float) -> Any:
    """Categorical log probabilities after temperature and inclusive nucleus cutoff."""
    import torch

    scores = logits.float() / temperature
    if not torch.isfinite(scores).all():
        raise ModelCallError(ErrorCode.MODEL_ERROR, "Local model produced nonfinite logits")
    if top_p < 1:
        sorted_scores, indices = torch.sort(scores, descending=True)
        cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores = scores.clone()
        scores[indices[remove]] = -torch.inf
    return torch.log_softmax(scores, dim=-1)


class LocalModelClient:
    synthetic = False

    def __init__(
        self,
        settings: LocalConfig,
        *,
        model: Any = None,
        tokenizer: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (model is None) != (tokenizer is None):
            raise ValueError("Inject both model and tokenizer or neither")
        self.settings = settings
        self._model = model
        self._tokenizer = tokenizer
        self._clock = clock
        self._lock = Lock()
        self._metadata_lock = Lock()
        self._metadata: OrderedDict[tuple[str, str, int], dict[str, Any]] = OrderedDict()
        if model is not None:
            self._prepare_model()

    @property
    def model(self) -> Any:
        """The loaded instance, for owner-controlled optimizer/freeze assertions."""
        return self._model

    @property
    def sft_identity(self) -> dict[str, str]:
        """Only loaded native Main sampling can supply Teacher/tokenizer identity.

        The tokenizer is loaded from the same registered local model directory.
        Asset preflight must establish its compatibility with the SFT target Main.
        """
        if self.settings.role_group != "main" or self._model is None or self._tokenizer is None:
            return {}
        return {
            "teacher_model_id": self.settings.model_id,
            "teacher_revision": self.settings.revision,
            "tokenizer_revision": self.settings.revision,
        }

    @cached_property
    def identity(self) -> dict[str, str | None]:
        """Bind checkpoints to content, not only a mutable local directory name.

        The manifest is computed once per loaded client. A resumed configured run
        constructs fresh clients and recomputes it before accepting the checkpoint.
        """
        return {
            key: local_asset_hash(Path(path)) if path is not None and Path(path).exists() else None
            for key, path in (
                ("model_sha256", self.settings.model_path),
                ("adapter_sha256", self.settings.adapter_path),
            )
        }

    def metadata_for(self, trace_ctx: TraceContext) -> dict[str, Any]:
        key = (trace_ctx.episode_id, trace_ctx.session_id, trace_ctx.main_step)
        with self._metadata_lock:
            return dict(self._metadata.get(key, {}))

    def _record_metadata(self, trace_ctx: TraceContext, **values: Any) -> None:
        key = (trace_ctx.episode_id, trace_ctx.session_id, trace_ctx.main_step)
        with self._metadata_lock:
            self._metadata.setdefault(key, {}).update(values)
            self._metadata.move_to_end(key)
            while len(self._metadata) > 256:
                self._metadata.popitem(last=False)

    def _prepare_model(self) -> None:
        if self.settings.role_group == "sub":
            if getattr(self._model, "peft_config", None):
                raise ModelCallError(
                    ErrorCode.PERMISSION_DENIED, "Frozen Sub cannot share a PEFT Main model"
                )
        lora_parameters = self._lora_parameter_ids()
        # A owns LoRA training state: preserve adapter flags exactly as supplied,
        # and freeze every base parameter, including PEFT's optional saved heads/biases.
        for parameter in self._model.parameters():
            if id(parameter) not in lora_parameters:
                parameter.requires_grad_(False)
        try:
            import torch

            self._model.to(device=self.settings.device, dtype=getattr(torch, self.settings.dtype))
        except (ImportError, RuntimeError, ValueError):
            raise ModelCallError(ErrorCode.MODEL_ERROR, "Local model device setup failed") from None

    def _lora_parameter_ids(self) -> set[int]:
        configs = getattr(self._model, "peft_config", None)
        if not configs:
            return set()
        try:
            from peft.tuners.lora.layer import LoraLayer

            if any(config.peft_type != "LORA" for config in configs.values()):
                raise ValueError("only LoRA is supported")
        except (ImportError, AttributeError, ValueError):
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "Main requires a supported LoRA adapter"
            ) from None
        allowed: set[int] = set()
        for layer in self._model.modules():
            if isinstance(layer, LoraLayer):
                for name in (*layer.adapter_layer_names, "lora_magnitude_vector"):
                    component = getattr(layer, name, None)
                    if component is not None:
                        allowed.update(id(parameter) for parameter in component.parameters())
        if not allowed:
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "Main LoRA parameters could not be identified"
            )
        return allowed

    def _load(self) -> None:
        if self._model is not None:
            return
        if self.settings.model_path is None or not Path(self.settings.model_path).is_dir():
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "An existing local model directory is required"
            )
        if self.settings.adapter_path is not None and not Path(self.settings.adapter_path).is_dir():
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "An existing local adapter directory is required"
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            path = str(self.settings.model_path)
            tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
            model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=getattr(torch, self.settings.dtype),
            )
            if self.settings.adapter_path is not None:
                from peft import PeftModel

                model = PeftModel.from_pretrained(
                    model,
                    str(self.settings.adapter_path),
                    local_files_only=True,
                    is_trainable=False,
                )
        except (ImportError, OSError, ValueError, RuntimeError):
            raise ModelCallError(
                ErrorCode.MODEL_ERROR, "Local model dependencies or assets could not be loaded"
            ) from None
        self._model, self._tokenizer = model, tokenizer
        self._prepare_model()

    def assert_optimizer_excludes(self, optimizer: Any) -> None:
        """Reject any Frozen Sub parameter in a trainer's optimizer, even if frozen."""
        if self.settings.role_group != "sub":
            raise ValueError("This assertion applies to Frozen Sub clients")
        self._load()
        parameters = tuple(self._model.parameters())
        if any(parameter.requires_grad for parameter in parameters):
            raise ModelCallError(
                ErrorCode.PERMISSION_DENIED, "Frozen Sub parameters became trainable"
            )
        identities = {id(parameter) for parameter in parameters}
        if any(id(p) in identities for group in optimizer.param_groups for p in group["params"]):
            raise ModelCallError(
                ErrorCode.PERMISSION_DENIED, "Optimizer contains Frozen Sub parameters"
            )

    def generate(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
    ) -> ModelResponse:
        return self.generate_limited(
            role,
            messages,
            tools,
            config,
            trace_ctx,
            max_output_tokens=self.settings.max_new_tokens,
            timeout=self.settings.timeout,
        )

    def generate_limited(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
        *,
        max_output_tokens: int,
        timeout: float,
    ) -> ModelResponse:
        check_limits(max_output_tokens, timeout)
        if (role == Role.MAIN) != (self.settings.role_group == "main"):
            raise ModelCallError(ErrorCode.PERMISSION_DENIED, "Local model role group mismatch")
        if role not in {Role.MAIN, Role.CODER} and tools:
            raise ModelCallError(ErrorCode.PERMISSION_DENIED, "Role cannot use host tools")
        start = self._clock()
        deadline = start + min(timeout, self.settings.timeout)
        if not self._lock.acquire(timeout=max(0, deadline - self._clock())):
            raise ModelCallError(ErrorCode.TIMEOUT, "Local model client is busy")
        self._record_metadata(
            trace_ctx,
            usage_unknown=True,
            output_tokens_observed=0,
            input_tokens=None,
            request_id=None,
            attempt_count=1,
            error_code=None,
        )
        try:
            self._load()
            return self._generate(
                role, messages, tools, config, trace_ctx, max_output_tokens, start, deadline
            )
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            self._record_metadata(
                trace_ctx,
                usage_unknown=True,
                error_code=exc.code.value if isinstance(exc, ModelCallError) else "MODEL_ERROR",
            )
            if isinstance(exc, ModelCallError):
                raise
            raise ModelCallError(ErrorCode.MODEL_ERROR, "Local model generation failed") from None
        finally:
            self._lock.release()

    def _generate(
        self,
        role: Role,
        messages: Sequence[Message],
        tools: Sequence[ToolName],
        config: RunConfig,
        trace_ctx: TraceContext,
        max_output_tokens: int,
        start: float,
        deadline: float,
    ) -> ModelResponse:
        import torch

        if self._clock() >= deadline:
            raise ModelCallError(ErrorCode.TIMEOUT, "Local model call deadline exceeded")
        if role != Role.MAIN and any(p.requires_grad for p in self._model.parameters()):
            raise ModelCallError(
                ErrorCode.PERMISSION_DENIED, "Frozen Sub parameters became trainable"
            )
        if role == Role.MAIN:
            allowed = self._lora_parameter_ids()
            if any(p.requires_grad and id(p) not in allowed for p in self._model.parameters()):
                raise ModelCallError(
                    ErrorCode.PERMISSION_DENIED, "Main base parameters became trainable"
                )
        chat = public_messages(messages)
        if role == Role.MAIN or tools:
            instruction = (
                'Return exactly one JSON object with keys "tool_name" and "arguments". '
                "Do not use Markdown or include reasoning. Select one allowed host tool. "
                "Available tool schemas: " + json.dumps(tool_schemas(tools), ensure_ascii=False)
            )
            # Preserve a model's one-system-message template without merging role histories.
            if chat and chat[0]["role"] == "system":
                chat[0] = {"role": "system", "content": chat[0]["content"] + "\n" + instruction}
            else:
                chat.insert(0, {"role": "system", "content": instruction})
        rendered = self._tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        encoded = self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        prefix = encoded["input_ids"].to(self.settings.device)
        if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] == 0:
            raise ModelCallError(ErrorCode.MODEL_ERROR, "Local tokenizer returned invalid prefix")
        maximum = min(max_output_tokens, self.settings.max_new_tokens)
        model_limit = getattr(self._model.config, "max_position_embeddings", None)
        context_limit = min(
            self.settings.max_context_tokens,
            model_limit if isinstance(model_limit, int) and model_limit > 0 else 2**31,
        )
        if prefix.shape[1] + maximum > context_limit:
            raise ModelCallError(
                ErrorCode.BUDGET_EXHAUSTED, "Local context limit would be exceeded"
            )
        input_ids = tuple(prefix[0].tolist())
        self._record_metadata(trace_ctx, input_tokens=len(input_ids))
        seed_material = f"{config.seed}:{trace_ctx.session_id}:{trace_ctx.main_step}:{role.value}"
        seed = int.from_bytes(hashlib.sha256(seed_material.encode()).digest()[:8], "big") % (2**63)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        eos = getattr(self._tokenizer, "eos_token_id", None)
        if eos is None:
            eos = getattr(self._model.config, "eos_token_id", None)
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos]))
        generated: list[int] = []
        probabilities: list[float] = []
        sequence = prefix
        was_training = self._model.training
        self._model.eval()
        try:
            with torch.inference_mode():
                for _ in range(maximum):
                    if self._clock() >= deadline:
                        raise ModelCallError(
                            ErrorCode.TIMEOUT, "Local model call deadline exceeded"
                        )
                    # No KV state crosses a step or role boundary; recomputation is deliberate.
                    output = self._model(
                        input_ids=sequence,
                        attention_mask=torch.ones_like(sequence),
                        use_cache=False,
                    )
                    logits = output.logits[0, -1]
                    if self.settings.do_sample:
                        distribution = behavior_logprobs(
                            logits, self.settings.temperature, self.settings.top_p
                        )
                        token = int(
                            torch.multinomial(
                                distribution.exp().cpu(), 1, generator=generator
                            ).item()
                        )
                        logprob = float(distribution[token].item())
                    else:
                        if not torch.isfinite(logits).all():
                            raise ModelCallError(ErrorCode.MODEL_ERROR, "Nonfinite local logits")
                        token = int(logits.argmax().item())
                        logprob = 0.0  # Actual greedy behavior assigns probability one.
                    generated.append(token)
                    probabilities.append(min(0.0, logprob))
                    self._record_metadata(trace_ctx, output_tokens_observed=len(generated))
                    if self._clock() >= deadline:
                        raise ModelCallError(
                            ErrorCode.TIMEOUT, "Local model call deadline exceeded"
                        )
                    sequence = torch.cat(
                        (sequence, torch.tensor([[token]], device=sequence.device)), dim=1
                    )
                    if token in eos_ids:
                        break
        finally:
            self._model.train(was_training)
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        generation = None
        if role == Role.MAIN:
            generation = MainGeneration(
                main_step=trace_ctx.main_step,
                input_ids=input_ids,
                generated_ids=tuple(generated),
                old_logprobs=tuple(probabilities),
                loss_mask=(True,) * len(generated),
                generation_params={
                    "do_sample": self.settings.do_sample,
                    "temperature": self.settings.temperature,
                    "top_p": self.settings.top_p,
                    "seed": seed,
                    "run_seed": config.seed,
                    "max_new_tokens": maximum,
                    "logprob_convention": (
                        "behavior_temperature_top_p"
                        if self.settings.do_sample
                        else "greedy_point_mass"
                    ),
                    "grpo_eligible": self.settings.do_sample,
                    "tool_format": "copatch_json_v1",
                    "use_cache": False,
                },
            )
        response = ModelResponse(
            requested_model=self.settings.model_id,
            returned_model=self.settings.model_id,
            model_revision=self.settings.revision,
            text=text,
            raw_tool_call=text if role == Role.MAIN or tools else None,
            action=optional_action(text, tools, trace_ctx) if role == Role.MAIN or tools else None,
            stop_reason="eos" if generated[-1] in eos_ids else "length",
            usage=TokenUsage(input_tokens=len(input_ids), output_tokens=len(generated)),
            elapsed_ms=max(0, int((self._clock() - start) * 1000)),
            main_generation=generation,
        )
        self._record_metadata(trace_ctx, usage_unknown=False)
        return response
