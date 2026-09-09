#!/usr/bin/env python3
"""Generate a deterministic first-token oracle for a Qwen chat prompt."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from run import QwenInt8Error, chat_template_token_ids, resolve_model


REFERENCE_FORMAT = "transformer_npu.first_token.v1"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.prompt:
        parser.error("--prompt must not be empty")
    return args


def generate_reference(args: argparse.Namespace) -> dict[str, object]:
    model_dir = resolve_model(args.model, local_only=args.local_files_only)
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as transformers_logging
    except ImportError as error:
        raise QwenInt8Error("PyTorch and Transformers are required") from error

    transformers_logging.disable_progress_bar()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise QwenInt8Error("--device cuda requested but CUDA is unavailable")
    device = (
        torch.device("cuda:0")
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )
    dtype_by_name = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if args.dtype == "auto":
        dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
    else:
        dtype = dtype_by_name[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        raise QwenInt8Error("CPU first-token reference does not support float16")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt_ids = chat_template_token_ids(
        tokenizer,
        ({"role": "user", "content": args.prompt},),
        enable_thinking=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    with torch.inference_mode():
        outputs = model(
            input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=device),
            use_cache=False,
            return_dict=True,
        )
        token_id = int(torch.argmax(outputs.logits[0, -1]).item())
    token_text = tokenizer.decode(
        [token_id],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return {
        "decode": "greedy_argmax",
        "dtype": str(dtype),
        "format": REFERENCE_FORMAT,
        "model": args.model,
        "model_path": str(model_dir),
        "prompt": args.prompt,
        "prompt_token_ids": prompt_ids,
        "prompt_utf8_hex": args.prompt.encode("utf-8").hex(),
        "token_id": token_id,
        "token_text": token_text,
        "token_utf8_hex": token_text.encode("utf-8").hex(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        reference = generate_reference(args)
    except QwenInt8Error as error:
        raise SystemExit(f"qwen_first_token_reference: {error}") from error
    rendered = json.dumps(reference, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
