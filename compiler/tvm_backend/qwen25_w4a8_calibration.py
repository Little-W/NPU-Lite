#!/usr/bin/env python3
"""Calibrate static W4A8 activations from the official Qwen2.5 AWQ model.

The calibration input is intentionally fixed: affine INT4 AWQ weights from
``Qwen/Qwen2.5-0.5B-Instruct-AWQ``, a single ChatML user turn containing
``你好``, deterministic CPU float32 evaluation of those dequantized AWQ codes,
and one greedy next-token decision.  Tokenizer files are resolved separately
and never cause a dense model weight to be downloaded.  Forward hooks observe
every prompt position at every transformer Linear boundary and the graph
boundaries needed by the static NPU exporter.  The full-position range is
required because one static NPU scale is shared by prompt prefill and decode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))


FORMAT = "transformer_npu.qwen25_w4a8_calibration.v2"
FORMAT_VERSION = 2
TOOL_VERSION = "1.1.0"
REQUIRED_CONDA_ENV = "tf_2_18"
MODEL_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
TOKENIZER_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = "你好"
DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)
DEFAULT_HEADROOM = 1.05
TARGET_MIN = -127
TARGET_MAX = 127
_MINIMUM_SCALE = 2.0**-24
_QUANTIZED_LINEAR_LEAVES = frozenset(
    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
)
_EXPECTED_GEOMETRY = {
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
}


class Qwen25CalibrationError(ValueError):
    """The requested run cannot produce the fixed calibration contract."""


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def symmetric_int8_scale(maximum: float, headroom: float = DEFAULT_HEADROOM) -> float:
    """Return a positive, finite binary32 scale for signed symmetric INT8."""

    if not math.isfinite(maximum) or maximum < 0.0:
        raise Qwen25CalibrationError(
            "activation maximum must be finite and non-negative"
        )
    if not math.isfinite(headroom) or headroom < 1.0:
        raise Qwen25CalibrationError("calibration headroom must be finite and >= 1")
    result = _f32(max(maximum * headroom / TARGET_MAX, _MINIMUM_SCALE))
    if not math.isfinite(result) or result <= 0.0:
        raise Qwen25CalibrationError(
            "activation scale is not representable as positive binary32"
        )
    return result


def _first_tensor(value: Any) -> Any:
    """Select the tensor-valued data output from common Transformers returns."""

    if isinstance(value, (tuple, list)):
        if not value:
            raise Qwen25CalibrationError("hook observed an empty tensor tuple")
        return _first_tensor(value[0])
    if isinstance(value, Mapping):
        for key in ("last_hidden_state", "logits"):
            if key in value:
                return _first_tensor(value[key])
    return value


@dataclass
class _ObservedRange:
    role: str
    shape: tuple[int, ...]
    source_dtype: str
    minimum: float
    maximum: float
    observations: int = 1

    @property
    def absolute_maximum(self) -> float:
        return max(abs(self.minimum), abs(self.maximum))

    def update(
        self,
        *,
        role: str,
        shape: tuple[int, ...],
        source_dtype: str,
        minimum: float,
        maximum: float,
        name: str,
    ) -> None:
        if role != self.role or shape != self.shape or source_dtype != self.source_dtype:
            raise Qwen25CalibrationError(
                f"tensor {name!r} changed role, shape, or dtype during calibration"
            )
        self.minimum = min(self.minimum, minimum)
        self.maximum = max(self.maximum, maximum)
        self.observations += 1


class ActivationRangeRecorder:
    """Collect finite per-tensor ranges without retaining model activations."""

    def __init__(self, *, decode_position_only: bool = False) -> None:
        self._ranges: dict[str, _ObservedRange] = {}
        self.decode_position_only = decode_position_only

    def observe(self, name: str, role: str, value: Any) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - CLI dependency error.
            raise Qwen25CalibrationError("PyTorch is required for calibration") from error
        tensor = _first_tensor(value)
        if not isinstance(tensor, torch.Tensor):
            raise Qwen25CalibrationError(f"hook {name!r} did not observe a tensor")
        if tensor.numel() == 0:
            raise Qwen25CalibrationError(f"hook {name!r} observed an empty tensor")
        detached = tensor.detach().to(dtype=torch.float32)
        if self.decode_position_only and detached.ndim >= 3:
            detached = detached[..., -1:, :]
        minimum, maximum = torch.aminmax(detached)
        minimum_value = float(minimum.cpu())
        maximum_value = float(maximum.cpu())
        if not math.isfinite(minimum_value) or not math.isfinite(maximum_value):
            raise Qwen25CalibrationError(f"hook {name!r} observed NaN or infinity")
        shape = tuple(int(dimension) for dimension in tensor.shape)
        source_dtype = str(tensor.dtype).removeprefix("torch.")
        current = self._ranges.get(name)
        if current is None:
            self._ranges[name] = _ObservedRange(
                role=role,
                shape=shape,
                source_dtype=source_dtype,
                minimum=minimum_value,
                maximum=maximum_value,
            )
        else:
            current.update(
                role=role,
                shape=shape,
                source_dtype=source_dtype,
                minimum=minimum_value,
                maximum=maximum_value,
                name=name,
            )

    def tensor_profiles(self, headroom: float = DEFAULT_HEADROOM) -> list[dict[str, Any]]:
        profiles: list[dict[str, Any]] = []
        for name, observed in sorted(self._ranges.items()):
            layer = _layer_index(name)
            profiles.append(
                {
                    "absolute_maximum": _f32(observed.absolute_maximum),
                    "layer": layer,
                    "maximum": _f32(observed.maximum),
                    "minimum": _f32(observed.minimum),
                    "name": name,
                    "observation_count": observed.observations,
                    "quantization": {
                        "dtype": "int8",
                        "scale": symmetric_int8_scale(
                            observed.absolute_maximum, headroom
                        ),
                        "zero_point": 0,
                    },
                    "role": observed.role,
                    "shape": list(observed.shape),
                    "source_dtype": observed.source_dtype,
                }
            )
        return profiles

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._ranges)


def _layer_index(name: str) -> int | None:
    fields = name.split(".")
    try:
        position = fields.index("layers")
        return int(fields[position + 1])
    except (ValueError, IndexError):
        return None


def _is_quantized_linear(name: str, module: Any) -> bool:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - CLI dependency error.
        raise Qwen25CalibrationError("PyTorch is required for calibration") from error
    fields = name.split(".")
    return (
        isinstance(module, torch.nn.Linear)
        and len(fields) >= 5
        and fields[0:2] == ["model", "layers"]
        and fields[-1] in _QUANTIZED_LINEAR_LEAVES
    )


def install_calibration_hooks(
    model: Any, recorder: ActivationRangeRecorder
) -> tuple[list[Any], tuple[str, ...]]:
    """Install hooks for all W4A8 Linear boundaries and key intermediates."""

    modules = dict(model.named_modules())
    handles: list[Any] = []
    quantized_linears: list[str] = []

    def add_input(module_name: str, role: str) -> None:
        module = modules[module_name]

        def hook(_module: Any, arguments: tuple[Any, ...]) -> None:
            if not arguments:
                raise Qwen25CalibrationError(
                    f"module {module_name!r} received no positional tensor input"
                )
            recorder.observe(f"{module_name}.input", role, arguments[0])

        handles.append(module.register_forward_pre_hook(hook))

    def add_output(module_name: str, role: str) -> None:
        module = modules[module_name]

        def hook(_module: Any, _arguments: tuple[Any, ...], output: Any) -> None:
            recorder.observe(f"{module_name}.output", role, output)

        handles.append(module.register_forward_hook(hook))

    for name, module in sorted(modules.items()):
        if _is_quantized_linear(name, module):
            quantized_linears.append(name)
            add_input(name, "quantized_linear_input")
            add_output(name, "quantized_linear_output")

    if not quantized_linears:
        raise Qwen25CalibrationError("model has no Qwen2.5 transformer Linear modules")

    fixed_outputs = {
        "model.embed_tokens": "embedding_output",
        "model.norm": "final_normalization_output",
        "lm_head": "logits",
    }
    for name, role in fixed_outputs.items():
        if name not in modules:
            raise Qwen25CalibrationError(f"model is missing required module {name!r}")
        add_output(name, role)

    layer_indices = sorted(
        {
            int(name.split(".")[2])
            for name in quantized_linears
            if name.startswith("model.layers.")
        }
    )
    for layer in layer_indices:
        prefix = f"model.layers.{layer}"
        required = {
            prefix: ("decoder_layer_input", "decoder_layer_output"),
            f"{prefix}.input_layernorm": (None, "input_normalization_output"),
            f"{prefix}.self_attn": (None, "attention_output"),
            f"{prefix}.post_attention_layernorm": (
                "post_attention_residual",
                "post_attention_normalization_output",
            ),
            f"{prefix}.mlp.act_fn": (None, "mlp_activation_output"),
            f"{prefix}.mlp": (None, "mlp_output"),
        }
        for name, (input_role, output_role) in required.items():
            if name not in modules:
                raise Qwen25CalibrationError(f"model is missing required module {name!r}")
            if input_role is not None:
                add_input(name, input_role)
            if output_role is not None:
                add_output(name, output_role)
    return handles, tuple(quantized_linears)


def remove_calibration_hooks(handles: Sequence[Any]) -> None:
    for handle in handles:
        handle.remove()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(document: Mapping[str, Any]) -> bytes:
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def attach_calibration_hash(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a SHA-256 over the canonical unhashed payload."""

    result = dict(document)
    result.pop("calibration_sha256", None)
    result["calibration_sha256"] = hashlib.sha256(_canonical_bytes(result)).hexdigest()
    return result


def verify_calibration_hash(document: Mapping[str, Any]) -> bool:
    expected = document.get("calibration_sha256")
    if not isinstance(expected, str):
        return False
    unhashed = dict(document)
    unhashed.pop("calibration_sha256", None)
    return expected == hashlib.sha256(_canonical_bytes(unhashed)).hexdigest()


def render_calibration(document: Mapping[str, Any]) -> str:
    return json.dumps(
        document, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    ) + "\n"


def write_calibration(document: Mapping[str, Any], output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=destination.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            temporary.write(render_calibration(document))
        Path(temporary_name).replace(destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _require_tf_2_18() -> None:
    active = os.environ.get("CONDA_DEFAULT_ENV")
    if active != REQUIRED_CONDA_ENV:
        raise Qwen25CalibrationError(
            f"calibration must run in conda environment {REQUIRED_CONDA_ENV!r}; "
            f"active environment is {active!r}"
        )


def _resolve_source(
    source: str,
    *,
    repository: str,
    allow_patterns: tuple[str, ...],
    local_files_only: bool,
) -> Path:
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve()
    if source != repository:
        raise Qwen25CalibrationError(
            f"calibration source must be {repository!r} or a local directory"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise Qwen25CalibrationError("huggingface_hub is required") from error
    try:
        return Path(
            snapshot_download(
                repo_id=source,
                allow_patterns=allow_patterns,
                local_files_only=local_files_only,
            )
        ).resolve()
    except Exception as error:
        raise Qwen25CalibrationError(f"cannot resolve model {source!r}: {error}") from error


def _validate_config(config: Any) -> None:
    if getattr(config, "model_type", None) != "qwen2":
        raise Qwen25CalibrationError("checkpoint model_type must be qwen2")
    for name, expected in _EXPECTED_GEOMETRY.items():
        observed = getattr(config, name, None)
        if observed != expected:
            raise Qwen25CalibrationError(
                f"checkpoint {name} must be {expected}, observed {observed!r}"
            )


def _snapshot_revision(model_dir: Path) -> str | None:
    if model_dir.parent.name == "snapshots":
        return model_dir.name
    return None


def chat_template_token_ids(encoded: Any) -> list[int]:
    """Normalize Transformers chat-template output to one flat token list."""

    if isinstance(encoded, Mapping):
        if "input_ids" not in encoded:
            raise Qwen25CalibrationError("chat template result has no input_ids")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise Qwen25CalibrationError("chat template did not return a token sequence")
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise Qwen25CalibrationError(
                "chat template returned more than one token sequence"
            )
        encoded = encoded[0]
    try:
        result = [int(value) for value in encoded]
    except (TypeError, ValueError) as error:
        raise Qwen25CalibrationError("chat template returned invalid token IDs") from error
    if not result:
        raise Qwen25CalibrationError("chat template returned no token IDs")
    return result


def calibrate(
    model_source: str = MODEL_REPOSITORY,
    *,
    tokenizer_source: str = TOKENIZER_REPOSITORY,
    local_files_only: bool = False,
    headroom: float = DEFAULT_HEADROOM,
) -> dict[str, Any]:
    """Run a fixed CPU forward from AWQ codes and return a hashed manifest."""

    _require_tf_2_18()
    model_dir = _resolve_source(
        model_source,
        repository=MODEL_REPOSITORY,
        allow_patterns=("config.json", "model.safetensors"),
        local_files_only=local_files_only,
    )
    tokenizer_dir = _resolve_source(
        tokenizer_source,
        repository=TOKENIZER_REPOSITORY,
        allow_patterns=(
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ),
        local_files_only=local_files_only,
    )
    config_path = model_dir / "config.json"
    weight_paths = sorted(model_dir.glob("*.safetensors"))
    if not config_path.is_file() or not weight_paths:
        raise Qwen25CalibrationError("AWQ checkpoint is missing config or safetensors weights")

    try:
        import torch
        import transformers
        from transformers import AutoTokenizer
        from transformers.utils import logging as transformers_logging
    except ImportError as error:
        raise Qwen25CalibrationError("PyTorch and Transformers are required") from error

    transformers_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    prompt_token_ids = chat_template_token_ids(
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": DEFAULT_PROMPT},
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
        )
    )

    from compiler.examples.qwen3_int8.chat_python_worker import load_awq_model

    model = load_awq_model(
        model_dir,
        torch,
        torch.device("cpu"),
        dtype=torch.float32,
    )
    _validate_config(model.config)
    model.to(torch.device("cpu"))
    model.eval()
    # Static W4A8 parameters are used for both sequential prompt prefill and
    # M=1 decode.  Calibrating only the last prompt row clips earlier rows and
    # corrupts the KV cache before the first generated token is evaluated.
    recorder = ActivationRangeRecorder(decode_position_only=False)
    handles, quantized_linears = install_calibration_hooks(model, recorder)
    try:
        with torch.inference_mode():
            output = model(
                input_ids=torch.tensor([prompt_token_ids], dtype=torch.long),
                use_cache=False,
                return_dict=True,
            )
    finally:
        remove_calibration_hooks(handles)

    token_id = int(torch.argmax(output.logits[0, -1]).item())
    token_text = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    expected_linear_count = _EXPECTED_GEOMETRY["num_hidden_layers"] * len(
        _QUANTIZED_LINEAR_LEAVES
    )
    if len(quantized_linears) != expected_linear_count:
        raise Qwen25CalibrationError(
            f"expected {expected_linear_count} quantized Linears, "
            f"observed {len(quantized_linears)}"
        )
    expected_linear_boundaries = {
        f"{name}.{boundary}"
        for name in quantized_linears
        for boundary in ("input", "output")
    }
    missing = sorted(expected_linear_boundaries - recorder.names)
    if missing:
        raise Qwen25CalibrationError(
            "forward did not execute every quantized Linear boundary: " + ", ".join(missing)
        )

    source_files = [config_path, *weight_paths]
    document: dict[str, Any] = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "tool_version": TOOL_VERSION,
        "model": {
            "architecture": "Qwen2ForCausalLM",
            "config_sha256": _sha256(config_path),
            "geometry": dict(sorted(_EXPECTED_GEOMETRY.items())),
            "repository": MODEL_REPOSITORY,
            "revision": _snapshot_revision(model_dir),
            "source_files": [
                {
                    "name": path.name,
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in source_files
            ],
        },
        "prompt": {
            "chat_template": "tokenizer.apply_chat_template(add_generation_prompt=True)",
            "role": "user",
            "system": DEFAULT_SYSTEM_PROMPT,
            "text": DEFAULT_PROMPT,
            "token_ids": prompt_token_ids,
            "utf8_hex": DEFAULT_PROMPT.encode("utf-8").hex(),
        },
        "method": {
            "activation_dtype": "int8",
            "checkpoint_quantization": "awq_affine_int4_group128",
            "calibration_samples": 1,
            "position_selection": "all_prompt_positions_for_prefill_and_m1_decode",
            "device": "cpu",
            "headroom": headroom,
            "model_dtype": "float32_dequantized_from_awq_codes",
            "quantization": "symmetric_per_tensor",
            "range": "absolute_maximum",
            "rounding": "nearest_even",
            "target_max": TARGET_MAX,
            "target_min": TARGET_MIN,
            "zero_point": 0,
        },
        "runtime": {
            "conda_environment": REQUIRED_CONDA_ENV,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "coverage": {
            "quantized_linear_count": len(quantized_linears),
            "quantized_linear_names": list(quantized_linears),
            "tensor_count": len(recorder.names),
        },
        "tensors": recorder.tensor_profiles(headroom),
        "reference_first_token": {
            "decode": "greedy_argmax",
            "id": token_id,
            "text": token_text,
            "utf8_hex": token_text.encode("utf-8").hex(),
        },
    }
    return attach_calibration_hash(document)


def _parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_REPOSITORY)
    parser.add_argument("--tokenizer", default=TOKENIZER_REPOSITORY)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        document = calibrate(
            arguments.model,
            tokenizer_source=arguments.tokenizer,
            local_files_only=arguments.local_files_only,
            headroom=arguments.headroom,
        )
        write_calibration(document, arguments.output)
    except Qwen25CalibrationError as error:
        print(f"qwen25_w4a8_calibration: {error}", file=sys.stderr)
        return 2
    token = document["reference_first_token"]
    coverage = document["coverage"]
    print(
        "QWEN25_W4A8_CALIBRATION_PASS "
        f"linears={coverage['quantized_linear_count']} "
        f"tensors={coverage['tensor_count']} "
        f"token_id={token['id']} "
        f"token_utf8_hex={token['utf8_hex']} "
        f"sha256={document['calibration_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ActivationRangeRecorder",
    "DEFAULT_HEADROOM",
    "DEFAULT_PROMPT",
    "DEFAULT_SYSTEM_PROMPT",
    "FORMAT",
    "FORMAT_VERSION",
    "MODEL_REPOSITORY",
    "TOKENIZER_REPOSITORY",
    "Qwen25CalibrationError",
    "attach_calibration_hash",
    "calibrate",
    "chat_template_token_ids",
    "install_calibration_hooks",
    "remove_calibration_hooks",
    "render_calibration",
    "symmetric_int8_scale",
    "verify_calibration_hash",
    "write_calibration",
]
