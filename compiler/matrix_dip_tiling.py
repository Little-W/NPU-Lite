"""Describe and assess Matrix tasks handled by the DiP fast path.

The instruction format is unchanged.  This module only gives the model
compiler one place to keep the shape and dtype requirements used by the
Matrix dispatch hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


INSTRUCTION_K_LIMIT = 64


@dataclass(frozen=True)
class DiPTileProfile:
    """One logical Matrix tile produced by the current DiP array."""

    dtype: str
    m: int
    n: int
    k_grain: int
    preferred_k: int = 16
    maximum_k: int = INSTRUCTION_K_LIMIT

    def as_dict(self) -> dict[str, int | str]:
        return {
            "dtype": self.dtype,
            "m": self.m,
            "n": self.n,
            "k_grain": self.k_grain,
            "preferred_k": self.preferred_k,
            "maximum_k": self.maximum_k,
        }


PROFILES = {
    "int8": DiPTileProfile(
        dtype="int8",
        m=16,
        n=16,
        k_grain=16,
    ),
    "int16": DiPTileProfile(
        dtype="int16",
        m=16,
        n=16,
        k_grain=16,
    ),
}


@dataclass(frozen=True)
class DiPAssessment:
    """Result of checking one emitted Matrix compute task."""

    eligible: bool
    reason: str
    profile: DiPTileProfile | None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "eligible": self.eligible,
            "reason": self.reason,
        }
        if self.profile is not None:
            result["tile"] = self.profile.as_dict()
        return result


def profile_for_dtype(dtype: str) -> DiPTileProfile | None:
    return PROFILES.get(dtype)


def assess_task(
    *,
    opcode: str,
    source_dtype: str,
    weight_dtype: str,
    destination_dtype: str,
    m: int,
    n: int,
    k: int,
    batch_count: int = 1,
    bias_present: bool = False,
    requant_present: bool = False,
    final_output: bool = True,
) -> DiPAssessment:
    """Check the fields that decide whether Matrix dispatch selects DiP."""

    profile = profile_for_dtype(source_dtype)
    if profile is None:
        return DiPAssessment(False, "unsupported_input_dtype", None)
    if weight_dtype != source_dtype:
        return DiPAssessment(False, "input_dtype_mismatch", profile)
    if opcode not in ("GEMM", "BMM"):
        return DiPAssessment(False, "unsupported_opcode", profile)
    if opcode == "GEMM" and batch_count != 1:
        return DiPAssessment(False, "gemm_batch_count_not_one", profile)
    if opcode == "BMM" and batch_count < 1:
        return DiPAssessment(False, "bmm_batch_count_invalid", profile)
    if destination_dtype != "int32":
        return DiPAssessment(False, "output_dtype_not_int32", profile)
    if bias_present:
        return DiPAssessment(False, "bias_present", profile)
    if requant_present:
        return DiPAssessment(False, "requant_present", profile)
    if not final_output:
        return DiPAssessment(False, "final_output_not_set", profile)
    if m != profile.m or n != profile.n:
        return DiPAssessment(False, "output_tile_shape_mismatch", profile)
    if k < 1:
        return DiPAssessment(False, "reduction_is_zero", profile)
    if k > profile.maximum_k:
        return DiPAssessment(False, "reduction_exceeds_instruction", profile)
    if k % profile.k_grain:
        return DiPAssessment(
            False,
            "reduction_granularity_mismatch",
            profile,
        )
    return DiPAssessment(True, "eligible", profile)


def automatic_tiling_profile(
    *,
    source_dtype: str,
    weight_dtype: str,
    destination_dtype: str,
    m: int,
    n: int,
    k: int,
    explicit_blocking: bool,
) -> tuple[DiPTileProfile | None, str]:
    """Choose DiP output tiling without changing unrelated Matrix shapes."""

    profile = profile_for_dtype(source_dtype)
    if profile is None:
        return None, "unsupported_input_dtype"
    if explicit_blocking:
        return None, "explicit_block_schedule"
    if weight_dtype != source_dtype:
        return None, "input_dtype_mismatch"
    if destination_dtype != "int32":
        return None, "output_dtype_not_int32"
    if k > profile.maximum_k:
        return None, "reduction_exceeds_instruction"
    if k < 1 or k % profile.k_grain:
        return None, "reduction_granularity_mismatch"
    if m % profile.m or n % profile.n:
        return None, "matrix_shape_not_tile_divisible"
    if m == profile.m and n == profile.n:
        return None, "direct_fast_path_task"
    return profile, "automatic_output_tiling"


def summarize_assessments(
    assessments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Count emitted DiP hits and stable fallback reason names."""

    reason_counts: dict[str, int] = {}
    eligible = 0
    for assessment in assessments:
        reason = str(assessment["reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if bool(assessment["eligible"]):
            eligible += 1
    return {
        "compute_task_count": len(assessments),
        "eligible_task_count": eligible,
        "fallback_task_count": len(assessments) - eligible,
        "fallback_reasons": {
            reason: count
            for reason, count in sorted(reason_counts.items())
            if reason != "eligible"
        },
    }
