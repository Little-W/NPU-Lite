#!/usr/bin/env python3
"""Generate a first-token semantic reference from the quantized CPU backend."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence


FORMAT = "transformer_npu.qwen25_quant_cpu_first_token.v2"
_TRACE = re.compile(r"^QWEN_CHAT_TOKEN_TRACE index=0 token_id=([0-9]+)$", re.MULTILINE)
_PACKAGE_MAGIC = b"QNPUAOT\0"
_PACKAGE_HEADER_BYTES = 192
_PACKAGE_MARKER_OFFSET = 168
_PACKAGE_COMPOSITION_ID_OFFSET = 172
_PACKAGE_COMPOSITION_ID_BYTES = 20


class QuantCPUReferenceError(RuntimeError):
    """The synchronized quantized CPU reference could not be generated."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_composition_contract(path: Path) -> dict[str, str]:
    """Return the exact compiler contract shared by CPU and CModel.

    The CPU executable consumes the compact ``.npu`` package while the staged
    CModel consumes the composition directory.  Recording both identities in
    the semantic reference prevents a rebuilt CModel image from being checked
    against a token produced by an older quantization/layout generation.
    """

    manifest = path / "composition.json"
    try:
        document = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise QuantCPUReferenceError(
            f"invalid NPU composition manifest: {manifest}"
        ) from error
    composition_sha256 = document.get("composition_sha256")
    if (
        not isinstance(composition_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", composition_sha256)
    ):
        raise QuantCPUReferenceError(
            "NPU composition has no valid composition_sha256"
        )
    return {
        "composition": str(path.resolve()),
        "composition_sha256": composition_sha256,
        "composition_manifest_sha256": _sha256(manifest),
    }


def _validate_package_composition(path: Path, composition_sha256: str) -> None:
    try:
        with path.open("rb") as stream:
            header = stream.read(_PACKAGE_HEADER_BYTES)
    except OSError as error:
        raise QuantCPUReferenceError(f"cannot read quantized package: {path}") from error
    if len(header) != _PACKAGE_HEADER_BYTES or header[:8] != _PACKAGE_MAGIC:
        raise QuantCPUReferenceError("quantized package header is invalid")
    marker = int.from_bytes(
        header[_PACKAGE_MARKER_OFFSET:_PACKAGE_MARKER_OFFSET + 4], "little"
    )
    if marker != 3:
        raise QuantCPUReferenceError(
            "quantized package is not bound to an NPU composition; rebuild it"
        )
    expected = bytes.fromhex(composition_sha256)[:_PACKAGE_COMPOSITION_ID_BYTES]
    actual = header[
        _PACKAGE_COMPOSITION_ID_OFFSET:
        _PACKAGE_COMPOSITION_ID_OFFSET + _PACKAGE_COMPOSITION_ID_BYTES
    ]
    if actual != expected:
        raise QuantCPUReferenceError(
            "quantized package and NPU composition are from different generations"
        )


def _parse_first_token(stderr: str) -> int:
    matches = _TRACE.findall(stderr)
    if len(matches) != 1:
        raise QuantCPUReferenceError(
            f"expected exactly one first-token trace, found {len(matches)}"
        )
    token = int(matches[0])
    if not 0 <= token < 151936:
        raise QuantCPUReferenceError(f"invalid Qwen2.5 token ID: {token}")
    return token


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--composition", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    for label, path in (("chat executable", args.chat), ("package", args.package)):
        if not path.is_file():
            raise QuantCPUReferenceError(f"{label} is missing: {path}")
    if not args.tokenizer.is_dir():
        raise QuantCPUReferenceError(f"tokenizer directory is missing: {args.tokenizer}")
    composition_contract = _load_composition_contract(args.composition)
    _validate_package_composition(
        args.package, composition_contract["composition_sha256"]
    )

    environment = os.environ.copy()
    environment["QWEN_CHAT_TOKEN_TRACE"] = "1"
    command = [
        str(args.chat),
        "--package", str(args.package),
        "--backend", "cpu",
        "--model-label", "Qwen2.5-0.5B-Instruct",
        "--require-awq",
        "--greedy",
        "--max-new-tokens", "1",
        "--max-context-tokens", "64",
    ]
    completed = subprocess.run(
        command,
        input=f"{args.prompt}\n/exit\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        timeout=args.timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise QuantCPUReferenceError(
            f"quantized CPU backend exited with {completed.returncode}:\n"
            f"{completed.stderr[-4000:]}"
        )
    token = _parse_first_token(completed.stderr)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    text = tokenizer.decode([token], skip_special_tokens=False)
    if not text:
        raise QuantCPUReferenceError("quantized CPU first token decodes to empty text")
    report = {
        "format": FORMAT,
        "backend": "synchronized_quantized_cpu",
        "numeric_path": "compiler_npu_quantized_graph",
        "reference_role": "quantized_functional_oracle",
        "decode": "greedy",
        "model_label": "Qwen2.5-0.5B-Instruct",
        "package": str(args.package.resolve()),
        "package_sha256": _sha256(args.package),
        "prompt": args.prompt,
        "token_id": token,
        "token_text": text,
        **composition_contract,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=args.output.parent, delete=False
    ) as stream:
        json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(args.output)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
