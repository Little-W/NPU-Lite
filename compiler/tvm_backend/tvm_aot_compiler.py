#!/usr/bin/env python3
"""Export a fixed-shape TVM Relax model as jointly compiled C sources."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_TRADITIONAL = _HERE.parent / "traditional"
if str(_TRADITIONAL) not in sys.path:
    sys.path.insert(0, str(_TRADITIONAL))

import npu_assembler
import tvm_relax_backend
import tvm_static_aot_compiler


def compile_relax_aot(
    input_path: Path,
    output_dir: Path,
    *,
    target_options: Mapping[str, int] | None = None,
    emit_raw: bool = False,
    calibration_profile: Path | Mapping[str, object] | None = None,
    quantize_float: bool = True,
) -> dict:
    """Generate CPU kernels, static scheduling, and NPU model C files."""

    return tvm_static_aot_compiler.compile_relax_static_aot(
        input_path,
        output_dir,
        target_options=target_options,
        emit_raw=emit_raw,
        calibration_profile=calibration_profile,
        quantize_float=quantize_float,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fixed-shape TVM AOT compiler."""

    return tvm_static_aot_compiler.main(argv)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError,
        tvm_relax_backend.RelaxBackendError,
        tvm_static_aot_compiler.StaticAotError,
        npu_assembler.CompileError,
    ) as error:
        raise SystemExit(f"TVM NPU AOT compilation failed: {error}") from error
