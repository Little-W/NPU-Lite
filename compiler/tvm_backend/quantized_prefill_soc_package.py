"""Link a bounded, row-independent W4A8 prefill Linear into a SoC image.

This regression uses the real compiler planner and command stream. It does not
claim to implement a complete Transformer prefill (causal attention is separate).
The Q25M4S1 envelope is retained, with flag bit 3 indicating the batch extension.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from compiler.traditional import npu_assembler
from compiler.tvm_backend.awq_w4a8_lowering import (
    AwqGemmWeights, pack_m4ts_v2_initial_state, pack_mqr4_v3_tiled_profiles,
)
from compiler.tvm_backend.quantized_prefill_linear import plan_quantized_prefill_linear
from compiler.tvm_backend import qwen25_mqr4_v2_soc_package as envelope


BATCH_FLAG = 8
EXTENSION_OFFSET = 200


def build_prefill_soc_package(weights: AwqGemmWeights, source: np.ndarray,
                              output: Path, *, ddr_base: int,
                              clipping_ratio: float = 0.98,
                              native_probe: bool = True,
                              max_panel_tiles: int = 16) -> dict:
    """Preserve W4 code/zp and validate each row against independent golden.

    All DMA references use selector 1 rooted at the image base. Descriptor
    pointers remain full absolute 40-bit addresses. No runtime CPU tensor copy
    or floating-point operation is required.
    """
    source = np.asarray(source, dtype="<f4")
    if (source.ndim != 2 or not 1 <= source.shape[0] <= 4
            or source.shape[1] != weights.k or not np.isfinite(source).all()):
        raise ValueError("source must have 1..4 finite FP32 rows of K elements")
    if isinstance(ddr_base, bool) or not isinstance(ddr_base, int) or ddr_base < 0 or ddr_base % 64:
        raise ValueError("DDR base must be nonnegative and 64-byte aligned")
    rows, k = source.shape
    n, groups = weights.n, weights.group_count
    if n % 8 or weights.group_size != 128:
        raise ValueError("batch ABI requires group-128 and N divisible by eight")
    profile, _ = pack_mqr4_v3_tiled_profiles(weights.scales, weights.signed_zero_points)
    panel = envelope._expected_tile_major_panel(weights)
    tiles = (n + 15) // 16
    # A safe upper bound also covers the single-row descriptor representation.
    descriptor_bytes = (rows + 2 + 2 * tiles) * 256
    source_offset = envelope._align(256 + descriptor_bytes)
    weight_offset = envelope._align(source_offset + source.nbytes)
    work_offset = envelope._align(weight_offset + len(panel))
    state_offset = envelope._align(work_offset + len(profile))
    wide_offset = state_offset + rows * 64
    shift_offset = envelope._align(wide_offset + rows * n * 8)
    scale_offset = envelope._align(shift_offset + rows * n)
    probe_a_offset = envelope._align(scale_offset + rows * 4)
    probe_b_offset = probe_a_offset + 512
    output_offset = envelope._align(probe_b_offset + 1024)
    probe_bytes = 256 if native_probe else 0
    output_bytes = rows * n * 2 + probe_bytes
    command_offset = envelope._align(output_offset + output_bytes)
    ddr = dict(source=ddr_base + source_offset, weight=ddr_base + weight_offset,
               profile=ddr_base + work_offset, state=ddr_base + state_offset,
               output=ddr_base + output_offset, descriptor=ddr_base + 256,
               wide=ddr_base + wide_offset, shift=ddr_base + shift_offset)
    plan = plan_quantized_prefill_linear(name="prefill", k=k, n=n,
        token_rows=rows, ddr=ddr, l1_bytes=0xE0000 if native_probe else 2 << 20,
        max_panel_tiles=max_panel_tiles)
    if plan.rows != rows:
        raise ValueError("requested rows do not fit the available prefill scratch")
    document = plan.document
    # Use explicit base-relative DMA AREFs, not the planner's window selectors.
    for tensor in document["tensors"].values():
        if tensor["space"] == "ddr":
            tensor["addr"] -= ddr_base
            tensor["base_select"] = "input"
    document["target"]["gaddr_bases"] = {"input": 0}
    golden_pairs = [envelope._mqr4_cpu_golden(weights, row, clipping_ratio)
                    for row in source]
    golden_output = b"".join(pair[0] for pair in golden_pairs)
    golden_scales = b"".join(pair[1] for pair in golden_pairs)
    probe_a = bytes(((g * 8 + lane + row * 3) % 31 - 15) & 255
                    for g in range(16) for row in range(4) for lane in range(8))
    # First 128x16 signed-code panel has exactly 1024 bytes in all cases.
    probe_b = panel[:1024]
    if native_probe:
        tensors = document["tensors"]
        for label, addr, size, space, dtype in (
            ("probe_a_ddr", probe_a_offset, 512, "ddr", "int8"),
            ("probe_b_ddr", probe_b_offset, 1024, "ddr", "int8"),
            ("probe_c_ddr", output_offset + rows * n * 2, 256, "ddr", "int8"),
            ("probe_a_l1", 0xE0000, 512, "l1", "int8"),
            ("probe_b_l1", 0xE1000, 1024, "l1", "int8"),
            ("probe_c_l1", 0xE2000, 1024, "l1", "int32"),
        ):
            tensors[label] = dict(addr=addr, region_bytes=size, space=space,
                                  dtype=dtype, **({"base_select": "input"}
                                                if space == "ddr" else {}))
        for label, size in (("a", 512), ("b", 1024)):
            document["operations"].append(dict(
                name=f"probe_load_{label}", engine="dma", opcode="COPY_1D",
                fields=dict(common=dict(src0=f"probe_{label}_ddr", dst=f"probe_{label}_l1"),
                            dma=dict(count=size, shape=[size]))))
        tensors["probe_b_matrix"] = dict(addr=0xE1000, region_bytes=1024,
                                         space="l1", dtype="int4")
        document["operations"].append(dict(
            name="probe_native_m4", engine="matrix", opcode="DIRECT_GEMM",
            fields=dict(common=dict(src0="probe_a_l1", src1="probe_b_matrix", dst="probe_c_l1"),
                        matrix=dict(m=4, n=16, k=128, compact_a=True,
                                    b_int4=True, final_output=True,
                                    overflow_mode="saturate"))))
        # C panel ABI: each column pair spans sixteen 64-bit row roots.
        # Copy only the four live rows; never compare unwritten padding.
        for pair in range(8):
            tensors[f"probe_c_pair_{pair}"] = dict(addr=0xE2000 + pair * 128,
                region_bytes=32, space="l1", dtype="int8")
            tensors[f"probe_c_out_{pair}"] = dict(addr=output_offset + rows * n * 2 + pair * 32,
                region_bytes=32, space="ddr", dtype="int8", base_select="input")
            document["operations"].append(dict(
                name=f"probe_store_{pair}", engine="dma", opcode="COPY_1D",
                fields=dict(common=dict(src0=f"probe_c_pair_{pair}", dst=f"probe_c_out_{pair}"),
                            dma=dict(count=32, shape=[32]))))
        a = np.array([[(inner + row * 3) % 31 - 15 for inner in range(128)]
                      for row in range(4)], dtype=np.int64)
        raw = a @ weights.signed_codes[:128, :16].astype(np.int64)
        if n < 16:
            # The packed panel pads absent columns with zero.
            raw = np.pad(raw, ((0, 0), (0, 16 - n)))
        golden_output += raw.reshape(4, 8, 2).transpose(1, 0, 2).astype("<i4").tobytes()
    scale_l1 = plan.allocations["output_scale"][0]
    document["tensors"].update({
        "scales_bytes": dict(addr=scale_l1, space="l1", dtype="int8", region_bytes=rows * 4),
        "scales_ddr": dict(addr=scale_offset, space="ddr", dtype="int8",
                           region_bytes=rows * 4, base_select="input"),
    })
    document["operations"].append(dict(
        name="store_scales", engine="dma", opcode="COPY_1D",
        fields=dict(common=dict(src0="scales_bytes", dst="scales_ddr"),
                    dma=dict(count=rows * 4, shape=[rows * 4]))))
    # Preserve the planner's dependencies and DMA/Matrix overlap. The final
    # drain protects CPU verification and the interrupt completion boundary.
    for index, op in enumerate(document["operations"]):
        op["command_id"] = index % 1024
        if op["name"].startswith("probe_") or op["name"] == "store_scales":
            op["flags"] = {"ordered": True}
    document["operations"].append(dict(name="drain", engine="control",
        opcode="GLOBAL_FENCE", flags={"ordered": True},
        fields={"control": {"engine_mask": 15}}))
    compiled, commands = npu_assembler.compile_document(document)
    descriptors = bytearray(descriptor_bytes)
    for item in compiled:
        if item.descriptor:
            offset = item.descriptor_addr - (ddr_base + 256)
            if offset < 0 or offset + len(item.descriptor) > descriptor_bytes:
                raise ValueError(f"descriptor exceeds section: offset={offset} "
                                 f"bytes={len(item.descriptor)} capacity={descriptor_bytes}")
            descriptors[offset:offset + len(item.descriptor)] = item.descriptor
    golden_offset = envelope._align(command_offset + len(commands))
    total = envelope._align(golden_offset + len(golden_output) + len(golden_scales))
    if total > 1 << 24 or ddr_base + total > 1 << 40:
        raise ValueError("prefill image exceeds DMA window or 40-bit address space")
    image = bytearray(total)
    image[:envelope.HEADER.size] = envelope.HEADER.pack(
        envelope.MAGIC, 1, 256, 7 | BATCH_FLAG, 0, k, n, groups, tiles,
        len(compiled), sum(bool(item.descriptor) for item in compiled), rows,
        ddr_base, total, 256, descriptor_bytes, source_offset, source.nbytes,
        weight_offset, len(panel), work_offset, output_offset - work_offset,
        output_offset, output_bytes, command_offset, len(commands), bytes(32))
    struct.pack_into("<Q", image, EXTENSION_OFFSET, scale_offset)
    for offset, payload in (
        (256, descriptors), (source_offset, source.tobytes()), (weight_offset, panel),
        (work_offset, profile), (state_offset, pack_m4ts_v2_initial_state(
            total_tiles=tiles, clipping_ratio=clipping_ratio) * rows),
        (probe_a_offset, probe_a), (probe_b_offset, probe_b),
        (command_offset, commands), (golden_offset, golden_output + golden_scales),
    ):
        image[offset:offset + len(payload)] = payload
    image[envelope.HEADER.size - 32:envelope.HEADER.size] = hashlib.sha256(image).digest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(image)
    manifest = dict(format="transformer_npu.quantized_prefill_soc.v1", rows=rows,
        k=k, n=n, command_count=len(compiled), bytes=total,
        sha256=hashlib.sha256(image).hexdigest(), native_m4_probe=native_probe,
        full_model_prefill=False, allocations=plan.allocations, traffic=plan.traffic)
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ddr-base", type=lambda v: int(v, 0), default=0x1000000000)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--columns", type=int, default=32)
    parser.add_argument("--panel-tiles", type=int, default=16)
    parser.add_argument("--no-native-probe", action="store_true")
    args = parser.parse_args()
    k, n = 256, args.columns
    inner, column = np.arange(k)[:, None], np.arange(n)[None, :]
    codes = ((inner * 3 + column * 7 + (inner * column) % 5 + 3) % 16).astype(np.uint8)
    zeros = np.array([[8] * n, [7] * n], dtype=np.uint8)
    scales = np.array([[0.001 + j * 0.00001 for j in range(n)],
                       [0.002 + j * 0.00001 for j in range(n)]], dtype=np.float32)
    weights = AwqGemmWeights(codes, zeros, scales, 128)
    # Rows differ in direction as well as range: proportional rows alone can
    # hide an incorrect A8-code/partial-sum cache reuse between token rows.
    source = np.array([(((np.arange(k) * (row * 4 + 3) + row * 19) % 97 - 48)
                         / 47.0) * (row + 1) ** 2
                       for row in range(args.rows)], dtype="<f4")
    print(json.dumps(build_prefill_soc_package(weights, source, args.output,
        ddr_base=args.ddr_base, max_panel_tiles=args.panel_tiles,
        native_probe=not args.no_native_probe), sort_keys=True))


if __name__ == "__main__":
    main()
