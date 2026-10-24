"""Compile a ByteLevel tokenizer into bounded, directly indexed UART bytes.

This table performs decoding only. Prompt tokenization remains on the host;
inference and KV remain on the SoC. No model tensors or expected answers are
embedded in the table. Raw byte pieces may split a UTF-8 character.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

MAGIC = b"NPUTOK1\0"
HEADER = struct.Struct("<8s6I4Q")
RECORD = struct.Struct("<II")
VALID = 1 << 31
SPECIAL = 1 << 30
MAX_TOKEN_BYTES = 4096


def _byte_alphabet() -> dict[str, int]:
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = list(values)
    extra = 0
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, codepoints), values, strict=True))


def compile_table(source: bytes, vocabulary_size: int, *, pad_to: int = 0) -> bytes:
    """Return NPUTOK1: 64-byte header, eight-byte records, raw byte blob."""
    if not 1 <= vocabulary_size <= 1 << 20:
        raise ValueError("invalid vocabulary size")
    tokenizer = json.loads(source)
    if tokenizer.get("decoder", {}).get("type") != "ByteLevel":
        raise ValueError("UART byte table requires an explicit ByteLevel decoder")
    model = tokenizer.get("model", {})
    if model.get("type") != "BPE" or not isinstance(model.get("vocab"), dict):
        raise ValueError("UART byte table requires BPE vocabulary")
    alphabet = _byte_alphabet()
    pieces: dict[int, tuple[bytes, bool]] = {}
    for text, index in model["vocab"].items():
        if type(index) is not int or not 0 <= index < vocabulary_size or index in pieces:
            raise ValueError("duplicate or out-of-range vocabulary ID")
        try:
            raw = bytes(alphabet[character] for character in text)
        except KeyError as error:
            raise ValueError("token contains a character outside ByteLevel alphabet") from error
        pieces[index] = (raw, False)
    for item in tokenizer.get("added_tokens", []):
        index = item.get("id")
        if type(index) is not int or not 0 <= index < vocabulary_size:
            raise ValueError("out-of-range added token ID")
        if type(item.get("special")) is not bool or not isinstance(item.get("content"), str):
            raise ValueError("invalid added token")
        pieces[index] = (b"" if item["special"] else item["content"].encode("utf-8"), item["special"])
    records = bytearray(vocabulary_size * RECORD.size)
    blob = bytearray()
    for index, (raw, special) in sorted(pieces.items()):
        if len(raw) > MAX_TOKEN_BYTES:
            raise ValueError("token exceeds UART byte bound")
        RECORD.pack_into(records, index * RECORD.size, len(blob),
                         VALID | (SPECIAL if special else 0) | len(raw))
        blob.extend(raw)
    blob_offset = HEADER.size + len(records)
    total = blob_offset + len(blob)
    header = HEADER.pack(MAGIC, 1, HEADER.size, vocabulary_size, RECORD.size, 1, 0,
                         HEADER.size, blob_offset, len(blob), total)
    if total >= 1 << 32 or pad_to and total > pad_to:
        raise ValueError("compiled tokenizer does not fit reserved byte region")
    return header + records + blob + bytes(max(0, pad_to - total))


def replace_package_tokenizer(package: Path, source: Path, output: Path) -> dict:
    """Replace only the tokenizer region; keep commands, offsets and KV intact.

    Useful for upgrading an existing exported package without retransmitting
    weights or rebuilding its quantized instruction graph.
    """
    if package.resolve() == output.resolve():
        raise ValueError("input package must remain immutable")
    with package.open("rb") as stream:
        header = stream.read(256)
    if len(header) != 256 or header[:8] != b"Q25FUL2\0":
        raise ValueError("expected reusable Q25FUL2 package")
    total = struct.unpack_from("<Q", header, 72)[0]
    tokenizer_offset, kv_offset = struct.unpack_from("<QQ", header, 120)
    if total != package.stat().st_size or not 256 <= tokenizer_offset < kv_offset <= total:
        raise ValueError("invalid package region bounds")
    raw = source.read_bytes()
    table = compile_table(raw, struct.unpack_from("<I", header, 32)[0], pad_to=len(raw))
    if len(table) > kv_offset - tokenizer_offset:
        raise ValueError("tokenizer overlaps KV region")
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists() or output.exists():
        raise ValueError("refusing to overwrite an existing package")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with package.open("rb") as source_stream, temporary.open("w+b") as target:
            for block in iter(lambda: source_stream.read(8 << 20), b""):
                target.write(block)
            target.seek(tokenizer_offset)
            target.write(table)
            # Q25FUL2 SHA-256 covers the whole image with bytes 136:168 zeroed.
            target.seek(136)
            target.write(bytes(32))
            target.flush()
            target.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: target.read(8 << 20), b""):
                digest.update(block)
            target.seek(136)
            target.write(digest.digest())
        temporary.rename(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return dict(format="npu.token_byte_table.v1", package=str(output),
                tokenizer_offset=tokenizer_offset, tokenizer_bytes=len(table),
                compiled_bytes=struct.unpack_from("<Q", table, 56)[0],
                original_package=str(package), changed_regions=["package_digest", "tokenizer"],
                unchanged_commands=True, unchanged_weights=True, unchanged_kv=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = replace_package_tokenizer(args.package, args.tokenizer, args.output)
    args.output.with_suffix(".tokenizer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
