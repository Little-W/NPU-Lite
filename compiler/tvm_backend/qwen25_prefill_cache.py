#!/usr/bin/env python3
"""Install one exact, CModel-generated prompt KV prefix into a Q25FUL2 image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path


HEADER = struct.Struct("<8s16I8Q32s")
HEADER_BYTES = 256
PACKAGE_DIGEST_OFFSET = 136
PREFILL_META_OFFSET = 168
PREFILL_META = struct.Struct("<8sIIQI4x")
PREFILL_MAGIC = b"Q25PRF1\0"
KV_RECORD_BYTES = 512


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _token_hash(tokens: list[int]) -> int:
    value = 14695981039346656037
    for token in tokens:
        for byte in struct.pack("<I", token):
            value ^= byte
            value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def install_prefill_cache(package: Path, kv_dump: Path, token_file: Path,
                          next_token: int, manifest_input: Path | None = None,
                          manifest_output: Path | None = None) -> dict[str, object]:
    tokens = [int(line.strip(), 0) for line in token_file.read_text().splitlines()
              if line.strip()]
    if not tokens:
        raise ValueError("prefill token sequence is empty")
    if any(token < 0 or token > 0xFFFFFFFF for token in tokens):
        raise ValueError("prefill token is outside uint32 range")
    kv_bytes = kv_dump.stat().st_size

    with package.open("r+b") as stream:
        header_data = stream.read(HEADER.size)
        if len(header_data) != HEADER.size:
            raise ValueError("truncated Q25FUL2 header")
        fields = HEADER.unpack(header_data)
        (magic, version, header_bytes, descriptor_bytes, _positions, _first,
         capacity, vocabulary, layers, kv_heads, head_dim, element_bytes,
         token_stride, _input_l1, _output_l1, flags, _command_count,
         total_bytes, _descriptor_offset, _command_offset, _embedding_offset,
         _weights_offset, _constants_offset, _tokenizer_offset, kv_offset,
         _digest) = fields
        if (magic != b"Q25FUL2\0" or version != 2 or
                header_bytes != HEADER_BYTES or descriptor_bytes != HEADER_BYTES):
            raise ValueError("package is not a Q25FUL2 reusable image")
        if total_bytes != package.stat().st_size:
            raise ValueError("Q25FUL2 declared size does not match file")
        if (next_token >= vocabulary or len(tokens) >= capacity or
                any(token >= vocabulary for token in tokens)):
            raise ValueError("next token or cached prefix exceeds package limits")
        if layers != 24 or kv_heads != 2 or head_dim != 64 or element_bytes != 2:
            raise ValueError("unsupported Qwen2.5 KV geometry")
        expected_stride = layers * 2 * kv_heads * head_dim * element_bytes
        if token_stride != expected_stride or capacity * token_stride > total_bytes - kv_offset:
            raise ValueError("invalid Q25FUL2 KV ring geometry")
        expected_dump_bytes = layers * len(tokens) * KV_RECORD_BYTES
        if kv_bytes != expected_dump_bytes:
            raise ValueError(
                f"KV prefix dump is {kv_bytes} bytes; expected {expected_dump_bytes}"
            )
        stream.seek(PREFILL_META_OFFSET)
        reserved = stream.read(HEADER_BYTES - PREFILL_META_OFFSET)
        if len(reserved) != HEADER_BYTES - PREFILL_META_OFFSET or any(reserved):
            raise ValueError("Q25FUL2 reserved prefill metadata is not empty")
        stream.seek(kv_offset)
        remaining = capacity * token_stride
        while remaining:
            block = stream.read(min(8 * 1024 * 1024, remaining))
            if not block or any(block):
                raise ValueError("Q25FUL2 KV ring must be empty before cache install")
            remaining -= len(block)

        dump = kv_dump.open("rb")
        for layer in range(layers):
            destination = kv_offset + layer * capacity * KV_RECORD_BYTES
            stream.seek(destination)
            data = dump.read(len(tokens) * KV_RECORD_BYTES)
            if len(data) != len(tokens) * KV_RECORD_BYTES:
                raise ValueError("truncated CModel KV dump")
            stream.write(data)
        dump.close()

        metadata = PREFILL_META.pack(
            PREFILL_MAGIC, 1, len(tokens), _token_hash(tokens), next_token
        )
        stream.seek(PREFILL_META_OFFSET)
        stream.write(metadata)
        stream.seek(PACKAGE_DIGEST_OFFSET)
        stream.write(bytes(32))
        stream.flush()
        os.fsync(stream.fileno())

    digest = hashlib.sha256()
    with package.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    package_digest = digest.digest()
    with package.open("r+b") as stream:
        stream.seek(PACKAGE_DIGEST_OFFSET)
        stream.write(package_digest)
        stream.flush()
        os.fsync(stream.fileno())

    manifest_path = manifest_input or package.parent / "manifest.json"
    manifest_destination = manifest_output or manifest_path
    result: dict[str, object] = {
        "format": "qwen25.q25ful2.fixed_prefill_cache.v1",
        "prefix_token_count": len(tokens),
        "prefix_token_hash_fnv1a64": f"0x{_token_hash(tokens):016x}",
        "next_token_id": next_token,
        "next_token_text": "你好" if next_token == 108386 else None,
        "kv_prefix_bytes": kv_bytes,
        "package_sha256": _file_sha256(package),
        "package_bytes": package.stat().st_size,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["fixed_prefill_cache"] = result
        manifest["package_sha256"] = result["package_sha256"]
        reusable = manifest.setdefault("artifacts", {}).setdefault(
            "reusable_package", {}
        )
        reusable.update({
            "file": package.name,
            "bytes": result["package_bytes"],
            "sha256": result["package_sha256"],
            "format": "Q25FUL2",
        })
        manifest_destination.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--kv-dump", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--next-token", required=True, type=lambda value: int(value, 0))
    parser.add_argument("--manifest-input", type=Path)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    print(json.dumps(install_prefill_cache(
        args.package, args.kv_dump, args.tokens, args.next_token,
        args.manifest_input, args.manifest_output
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
