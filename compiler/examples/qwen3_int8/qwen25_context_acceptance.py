#!/usr/bin/env python3
"""Run real CPU/CModel chat with a declared context limit and retained KV.

Only the small memory case has automatic semantic checks. Open conversation
requires reading the saved text; successful execution does not certify quality.
No prefix KV, forced token, truncated prompt, or synthetic cache is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import struct
import time


MEMORY_PROMPTS = (
    "请记住数字314159，并只回答“已记住”。",
    "刚才的数字是什么？只回答数字。",
    "请把名称Qwen和第二轮回答的数字原样写在同一句，格式为“Qwen 数字”。",
)
METRIC = re.compile(
    r"QWEN_CHAT_TOKEN_METRIC index=(\d+) token_id=(\d+) terminal=([01]) "
    r"context_tokens=(\d+) kv_tokens=(\d+) wall_seconds=([\d.]+)"
)
SAMPLING = [
    "--do-sample", "--temperature", "0.7", "--top-p", "0.8", "--top-k", "20",
    "--repetition-penalty", "1.1", "--seed", "42",
]
FORBIDDEN_ENV = (
    "QWEN_CHAT_TEACHER_FORCE_IDS", "QWEN_NPU_QUANT_PROMPT_PREFIX_TOKENS",
    "QWEN_ALLOW_LEGACY_NUMERICS",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cmodel"), required=True)
    parser.add_argument("--reference-kind", choices=("quantized", "awq-float"), default="quantized")
    parser.add_argument("--case", choices=("memory", "open"), required=True)
    parser.add_argument("--max-context-tokens", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=341)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.max_context_tokens <= 32768) or args.max_new_tokens < 1:
        parser.error("invalid context or generation limit")
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.reference_kind == "awq-float" and args.backend != "cpu":
        parser.error("the AWQ floating operator baseline requires --backend cpu")
    for path in (args.chat, args.package):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    hardware_numerics = False
    compiled_rope_capacity = None
    if args.reference_kind == "quantized":
        with args.package.open("rb") as stream:
            header = stream.read(192)
            if len(header) != 192 or header[:8] != b"QNPUAOT\0":
                parser.error("invalid quantized package header")
            stream.seek(struct.unpack_from("<Q", header, 112)[0])
            for _ in range(struct.unpack_from("<I", header, 96)[0]):
                record = stream.read(112)
                if len(record) != 112:
                    parser.error("truncated package tensor table")
                if record[:72].split(b"\0")[0] == b"rope.coefficients.fp32":
                    hardware_numerics = True
                    compiled_rope_capacity = struct.unpack_from("<I", record, 80)[0]
        if not hardware_numerics or compiled_rope_capacity < args.max_context_tokens:
            parser.error("export the RTL numerical package with sufficient FP32 RoPE capacity first")
    if any(os.environ.get(name) for name in FORBIDDEN_ENV):
        parser.error("unset forced-token/prompt-truncation environment variables")
    if args.case == "memory":
        prompts = list(MEMORY_PROMPTS)
    else:
        fixture = Path(__file__).resolve().parents[2] / "tests/data/qwen25_open_three_turn_zh.txt"
        prompts = [line for line in fixture.read_text().splitlines()
                   if line.strip() and not line.startswith("/")]
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = Path(str(prefix) + ".stdout")
    stderr_path = Path(str(prefix) + ".stderr")
    report_path = Path(str(prefix) + ".json")
    input_path = Path(str(prefix) + ".input.txt")
    input_path.write_text("\n".join([*prompts, "/exit", ""]))
    command = [str(args.chat.resolve()), "--package", str(args.package.resolve()),
               "--backend", args.backend, "--model-label", "Qwen2.5-0.5B-Instruct",
               "--require-awq-float-reference" if args.reference_kind == "awq-float" else "--require-awq", *SAMPLING,
               "--max-context-tokens", str(args.max_context_tokens),
               "--max-new-tokens", str(args.max_new_tokens)]
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                       OMP_DYNAMIC="FALSE", QWEN_CHAT_TOKEN_METRIC="1",
                       QWEN_NPU_PREFILL_PROGRESS="1", QWEN_MQR4_TOKEN_PROFILE="1")
    # Diagnostic dumps can materially alter runtime and may silently fill disk.
    for name in tuple(environment):
        if name.endswith("_DUMP") or name in ("QWEN_CHAT_LOGITS_TOPK", "QWEN_CHAT_TOKEN_TRACE", "QWEN_CPU_DIAGNOSTIC_HASH", "QWEN_CPU_DIAGNOSTIC_DIR"):
            environment.pop(name)
    report = {
        "format": "transformer_npu.qwen25_context_acceptance.v1",
        "state": "starting", "backend": args.backend, "case": args.case,
        "reference_kind": args.reference_kind,
        "hardware_numerics": hardware_numerics,
        "compiled_rope_capacity": compiled_rope_capacity,
        "command": command, "package_sha256": sha256(args.package),
        "executable_sha256": sha256(args.chat),
        "maximum_context_tokens": args.max_context_tokens,
        "maximum_new_tokens_per_turn": args.max_new_tokens,
        "threads": args.threads, "prompts": prompts,
        "stdout": str(stdout_path), "stderr": str(stderr_path),
        "semantic_status": "pending", "full_32k_occupancy_verified": False,
    }
    shared_library = args.chat.resolve().parent / "libqwen25_cmodel.so"
    if shared_library.is_file():
        report["cmodel_library_sha256"] = sha256(shared_library)
    write_report(report_path, report)
    start = time.monotonic()
    with input_path.open("rb") as source, stdout_path.open("wb") as output, stderr_path.open("wb") as error:
        process = subprocess.Popen(command, stdin=source, stdout=output,
                                   stderr=error, env=environment)
        report.update(state="running", pid=process.pid)
        write_report(report_path, report)
        returncode = process.wait()
    text = stdout_path.read_text(errors="replace")
    errors = stderr_path.read_text(errors="replace")
    replies = [part.split("\n你> ", 1)[0].strip()
               for part in text.split("你> Qwen> ")[1:]]
    turns: list[list[dict]] = []
    continuous = True
    previous_kv = 0
    for match in METRIC.finditer(errors):
        index, token, terminal, context, kv = map(int, match.groups()[:5])
        if index == 0:
            turns.append([])
        if not turns or index != len(turns[-1]):
            continuous = False
            break
        continuous &= kv >= previous_kv
        previous_kv = kv
        turns[-1].append(dict(index=index, token_id=token, terminal=bool(terminal),
                             context_tokens=context, kv_tokens=kv,
                             host_wall_seconds=float(match[6])))
    within_capacity = all(m["context_tokens"] + (not m["terminal"]) <= args.max_context_tokens
                          and m["kv_tokens"] <= args.max_context_tokens for t in turns for m in t)
    complete = returncode == 0 and len(turns) == len(prompts) and len(replies) == len(prompts) and continuous and within_capacity
    checks = {"process_success": returncode == 0, "all_turns_observed": complete,
              "persistent_kv_monotonic": continuous,
              "all_tokens_within_context_capacity": within_capacity,
              "all_turns_naturally_stop": complete and all(t and t[-1]["terminal"] for t in turns)}
    if args.case == "memory":
        checks.update(
            acknowledgment=len(replies) > 0 and "已记住" in replies[0],
            recalls_exact_fact=len(replies) > 1 and "314159" in replies[1],
            preserves_name_and_fact=len(replies) > 2 and "qwen" in replies[2].lower() and "314159" in replies[2],
        )
        semantic_status = "passed" if all(checks.values()) else "failed"
    else:
        semantic_status = "manual_review_required" if complete else "execution_failed"
    report.update(
        state="finished", exit_code=returncode, host_wall_seconds=time.monotonic() - start,
        execution_passed=complete, checks=checks, semantic_status=semantic_status,
        actual_max_kv_tokens=max((m["kv_tokens"] for t in turns for m in t), default=0),
        actual_max_context_tokens=max((m["context_tokens"] for t in turns for m in t), default=0),
        turns=[dict(prompt=p, response=replies[i] if i < len(replies) else None,
                    metrics=turns[i] if i < len(turns) else []) for i, p in enumerate(prompts)],
    )
    write_report(report_path, report)
    print(json.dumps({key: report[key] for key in (
        "state", "backend", "case", "exit_code", "execution_passed",
        "semantic_status", "actual_max_kv_tokens", "host_wall_seconds")}, ensure_ascii=False), flush=True)
    return 0 if complete and semantic_status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
