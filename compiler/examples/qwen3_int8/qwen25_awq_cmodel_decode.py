#!/usr/bin/env python3
"""Run one Qwen2.5 decode position through the AWQ Linear CModel image.

The prompt prefix is evaluated by the official affine-AWQ Python oracle to
construct the KV cache.  During the final prompt position every composed
Linear, including the compiler-quantized W4A8 LM Head when present, is
replaced by the generated command stream executed by the functional CModel.
The embedding and non-Linear transformer operators remain in the oracle for
this staged integration gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from compiler.examples.qwen3_int8.chat_python_worker import load_awq_model
from compiler.examples.qwen3_int8.run import chat_template_token_ids


_INDEX_MAGIC = b"QWIX1\0\0\0"
_REQUEST_MAGIC = 0x31525751
_RESPONSE_MAGIC = 0x31535051
_DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)


class CModelDecodeError(RuntimeError):
    """The staged Qwen2.5 CModel decode contract could not be satisfied."""


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise CModelDecodeError("CModel runner ended inside a response")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _inside(directory: Path, filename: object) -> Path:
    if not isinstance(filename, str) or not filename:
        raise CModelDecodeError("composition artifact filename is invalid")
    path = (directory / filename).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as error:
        raise CModelDecodeError("composition artifact escapes its directory") from error
    if not path.is_file():
        raise CModelDecodeError(f"composition artifact is missing: {path}")
    return path


def _build_index(document: dict[str, Any], path: Path) -> None:
    segments = document.get("segments")
    if not isinstance(segments, list) or not segments:
        raise CModelDecodeError("composition has no segments")
    payload = bytearray(
        _INDEX_MAGIC
        + struct.pack(
            "<II", len(segments), int(document["l1_layout"]["activation"]["base"])
        )
    )
    for segment in segments:
        command = segment["command_image"]
        weight = segment["weight_image"]
        parameter = segment["parameter_image"]
        first, stop = segment["columns"]
        payload.extend(
            struct.pack(
                "<QIQIQIIII",
                int(command["offset"]),
                int(command["size_bytes"]),
                int(weight["offset"]),
                int(weight["size_bytes"]),
                int(parameter["offset"]),
                int(parameter["size_bytes"]),
                int(first),
                int(stop),
                int(document["l1_layout"]["output_tile"]["base"]),
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class CModelStream:
    """Own one persistent CModel process and aggregate segment counters."""

    def __init__(
        self,
        runner: Path,
        directory: Path,
        document: dict[str, Any],
        index_path: Path,
    ) -> None:
        _build_index(document, index_path)
        artifacts = document["artifacts"]
        commands = _inside(directory, artifacts["commands"]["file"])
        weights = _inside(directory, artifacts["weights"]["file"])
        parameters = _inside(directory, artifacts["parameters"]["file"])
        self.process = subprocess.Popen(
            [str(runner), str(commands), str(weights), str(parameters), str(index_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise CModelDecodeError("cannot create CModel runner pipes")
        self.cycles = 0
        self.core_active_cycles = 0
        self.dma_active_cycles = 0
        self.matrix_mac_active_cycles = 0
        self.command_count = 0
        self.segment_count = 0
        self.dma_ledger = {
            "stream_read_bytes": 0,
            "stream_read_transactions": 0,
            "stream_read_cycles": 0,
            "scalar_read_bytes": 0,
            "scalar_read_cycles": 0,
            "scalar_write_bytes": 0,
            "scalar_write_cycles": 0,
            "l1_source_cycles": 0,
            "l1_destination_cycles": 0,
            "element_cycles": 0,
            "fixed_cycles": 0,
        }

    def execute(self, segment_index: int, activation: np.ndarray, outputs: int) -> np.ndarray:
        activation_i8 = np.ascontiguousarray(activation, dtype=np.int8).reshape(-1)
        request = struct.pack(
            "<IIII", _REQUEST_MAGIC, segment_index, activation_i8.nbytes, outputs
        )
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(request)
        self.process.stdin.write(activation_i8.tobytes())
        self.process.stdin.flush()
        response = _read_exact(self.process.stdout, 136)
        values = struct.unpack("<IIII15Q", response)
        magic, status, output_bytes, commands = values[:4]
        cycles, core, dma, matrix = values[4:8]
        if magic != _RESPONSE_MAGIC:
            raise CModelDecodeError("CModel runner returned an invalid response magic")
        if status != 0 or output_bytes != outputs:
            raise CModelDecodeError(
                f"CModel segment {segment_index} failed: status={status}, "
                f"output_bytes={output_bytes}, expected={outputs}"
            )
        result = np.frombuffer(_read_exact(self.process.stdout, output_bytes), dtype=np.int8).copy()
        self.cycles += cycles
        self.core_active_cycles += core
        self.dma_active_cycles += dma
        self.matrix_mac_active_cycles += matrix
        self.command_count += commands
        self.segment_count += 1
        for key, value in zip(self.dma_ledger, values[8:], strict=True):
            self.dma_ledger[key] += value
        return result

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        return_code = self.process.wait()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace") \
            if self.process.stderr is not None else ""
        if return_code != 0:
            raise CModelDecodeError(
                f"CModel runner exited with {return_code}: {stderr.strip()}"
            )


class LinearCModelSubstitution:
    """Temporarily route every composed decoder Linear through CModel."""

    def __init__(
        self,
        model: Any,
        torch_module: Any,
        stream: CModelStream,
        document: dict[str, Any],
    ) -> None:
        self.model = model
        self.torch = torch_module
        self.stream = stream
        self.document = document
        self.originals: dict[str, Any] = {}
        self.executed: list[str] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.activations: dict[int, np.ndarray] = {}
        segments_by_linear: dict[int, list[int]] = defaultdict(list)
        for segment_index, segment in enumerate(document["segments"]):
            segments_by_linear[int(segment["linear_index"])].append(segment_index)
        self.segments_by_linear = dict(segments_by_linear)

    def _forward(self, linear_index: int, name: str, values: Any) -> Any:
        plan = self.document["linears"][linear_index]
        if values.numel() != int(plan["k"]):
            raise CModelDecodeError(
                f"{name} received {values.numel()} elements; staged CModel requires M=1, K={plan['k']}"
            )
        scale = float(plan["activation_scale"])
        activation = np.clip(
            np.rint(values.detach().float().cpu().numpy().reshape(-1) / scale),
            -127,
            127,
        ).astype(np.int8)
        if linear_index in self.activations:
            raise CModelDecodeError(f"{name} executed more than once at the decode position")
        self.activations[linear_index] = activation.copy()
        input_saturation = float(np.mean(np.abs(activation.astype(np.int16)) == 127))
        quantized = np.empty(int(plan["n"]), dtype=np.int8)
        for segment_index in self.segments_by_linear[linear_index]:
            segment = self.document["segments"][segment_index]
            first, stop = (int(item) for item in segment["columns"])
            quantized[first:stop] = self.stream.execute(
                segment_index, activation, stop - first
            )
        output = quantized.astype(np.float32) * float(plan["output_scale"])
        with self.torch.inference_mode():
            reference_tensor = self.originals[name](values)
        reference = reference_tensor.detach().float().cpu().numpy().reshape(-1)
        difference = output.astype(np.float64) - reference.astype(np.float64)
        denominator = float(
            np.linalg.norm(output.astype(np.float64))
            * np.linalg.norm(reference.astype(np.float64))
        )
        cosine = float(np.dot(output, reference) / denominator) if denominator else 1.0
        reference_rms = float(np.sqrt(np.mean(reference.astype(np.float64) ** 2)))
        rmse = float(np.sqrt(np.mean(difference**2)))
        self.diagnostics.append(
            {
                "cosine": cosine,
                "input_saturation_fraction": input_saturation,
                "name": name,
                "normalized_rmse": rmse / max(reference_rms, 1.0e-12),
                "saturation_fraction": float(np.mean(np.abs(quantized.astype(np.int16)) == 127)),
            }
        )
        self.executed.append(name)
        return self.torch.from_numpy(output).to(
            device=values.device, dtype=values.dtype
        ).reshape(*values.shape[:-1], int(plan["n"]))

    def __enter__(self) -> LinearCModelSubstitution:
        modules = dict(self.model.named_modules())
        for linear_index, plan in enumerate(self.document["linears"]):
            name = str(plan["name"])
            module = modules.get(name)
            if module is None:
                raise CModelDecodeError(f"model has no composed Linear {name}")
            self.originals[name] = module.forward

            def forward(bound_module: Any, values: Any, *, _index: int = linear_index,
                        _name: str = name) -> Any:
                del bound_module
                return self._forward(_index, _name, values)

            module.forward = types.MethodType(forward, module)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        modules = dict(self.model.named_modules())
        for name, forward in self.originals.items():
            modules[name].forward = forward

    def write_activation_bundle(
        self, manifest_path: Path, *, expected_token: int
    ) -> None:
        image_path = manifest_path.with_suffix(".bin")
        payload = bytearray()
        records: list[dict[str, Any]] = []
        for linear_index, plan in enumerate(self.document["linears"]):
            activation = self.activations.get(linear_index)
            if activation is None:
                raise CModelDecodeError(
                    f"cannot export activation bundle: missing {plan['name']}"
                )
            payload.extend(bytes((-len(payload)) % 64))
            offset = len(payload)
            encoded = activation.tobytes()
            payload.extend(encoded)
            records.append(
                {
                    "bytes": len(encoded),
                    "linear_index": linear_index,
                    "name": plan["name"],
                    "offset": offset,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                }
            )
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(payload)
        manifest = {
            "activation_image": image_path.name,
            "activation_image_bytes": len(payload),
            "activation_image_sha256": hashlib.sha256(payload).hexdigest(),
            "composition_sha256": self.document["composition_sha256"],
            "expected_token_id": expected_token,
            "format": "transformer_npu.qwen25_awq_decode_activations.v1",
            "linears": records,
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=_ROOT / ".work/models/qwen25_awq")
    parser.add_argument("--tokenizer", type=Path, default=_ROOT / ".work/models/qwen25_tokenizer")
    parser.add_argument(
        "--composition", type=Path,
        default=_ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_w4a8_composition_v1",
    )
    parser.add_argument(
        "--runner", type=Path,
        default=_ROOT / ".work/qwen2_5_0_5b_int4/qwen25_awq_stream_cmodel_runner",
    )
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--system-prompt", default=_DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=40_000_000,
        help="fail when the staged CModel token exceeds this cycle budget",
    )
    parser.add_argument(
        "--verbose-diagnostics",
        action="store_true",
        help="include per-Linear quantization diagnostics in the JSON report",
    )
    parser.add_argument(
        "--activation-bundle",
        type=Path,
        help="write final-position INT8 Linear inputs for staged SoC validation",
    )
    args = parser.parse_args(argv)
    if args.max_cycles <= 0:
        parser.error("--max-cycles must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoTokenizer

    if not args.runner.is_file():
        raise CModelDecodeError(f"CModel stream runner is missing: {args.runner}")
    composition_path = args.composition / "composition.json"
    document = json.loads(composition_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    messages = [
        {"role": "system", "content": args.system_prompt},
        {"role": "user", "content": args.prompt},
    ]
    prompt_ids = chat_template_token_ids(tokenizer, messages, enable_thinking=False)
    if len(prompt_ids) < 2:
        raise CModelDecodeError("chat prompt must contain at least two tokens")
    device = torch.device(args.device)
    model = load_awq_model(args.model, torch, device)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        oracle = model(input_ids=input_ids, use_cache=False, return_dict=True)
        oracle_token = int(torch.argmax(oracle.logits[0, -1]).item())
        prefix = model(input_ids=input_ids[:, :-1], use_cache=True, return_dict=True)
    del oracle
    torch.cuda.empty_cache()

    index_path = args.composition / "segments.qwix.bin"
    stream = CModelStream(args.runner.resolve(), args.composition.resolve(), document, index_path)
    started = time.monotonic()
    substitution = LinearCModelSubstitution(model, torch, stream, document)
    try:
        with torch.inference_mode(), substitution:
            result = model(
                input_ids=input_ids[:, -1:],
                past_key_values=prefix.past_key_values,
                use_cache=False,
                return_dict=True,
            )
        actual_token = int(torch.argmax(result.logits[0, -1]).item())
    finally:
        stream.close()
    wall_seconds = time.monotonic() - started
    expected_linears = len(document["linears"])
    if len(substitution.executed) != expected_linears:
        raise CModelDecodeError(
            f"executed {len(substitution.executed)} Linears, expected {expected_linears}"
        )
    if args.activation_bundle is not None:
        substitution.write_activation_bundle(
            args.activation_bundle, expected_token=oracle_token
        )
    report = {
        "actual_token_id": actual_token,
        "actual_token_text": tokenizer.decode([actual_token], skip_special_tokens=False),
        "cmodel_commands": stream.command_count,
        "cmodel_core_active_cycles": stream.core_active_cycles,
        "cmodel_cycles": stream.cycles,
        "cmodel_dma_active_cycles": stream.dma_active_cycles,
        "cmodel_dma_ledger": stream.dma_ledger,
        "cmodel_matrix_mac_active_cycles": stream.matrix_mac_active_cycles,
        "cmodel_segments": stream.segment_count,
        "executed_linears": len(substitution.executed),
        "lm_head_on_cmodel": any(
            plan.get("name") == "lm_head" for plan in document["linears"]
        ),
        "oracle_token_id": oracle_token,
        "oracle_token_text": tokenizer.decode([oracle_token], skip_special_tokens=False),
        "prompt": args.prompt,
        "prompt_tokens": len(prompt_ids),
        "staged_top1_match": actual_token == oracle_token,
        "staged_cycle_budget": args.max_cycles,
        "staged_cycle_budget_met": stream.cycles <= args.max_cycles,
        "staged_simulated_token_s_at_100mhz": 100_000_000.0 / stream.cycles,
        "wall_seconds": wall_seconds,
    }
    if args.verbose_diagnostics:
        report["first_linear_diagnostics"] = substitution.diagnostics[:14]
        report["worst_linear_diagnostics"] = sorted(
            substitution.diagnostics,
            key=lambda item: (float(item["cosine"]), -float(item["normalized_rmse"])),
        )[:12]
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if actual_token != oracle_token:
        return 2
    return 0 if stream.cycles <= args.max_cycles else 3


if __name__ == "__main__":
    raise SystemExit(main())
