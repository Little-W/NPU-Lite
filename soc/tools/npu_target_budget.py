#!/usr/bin/env python3
"""Compare a physical MAC configuration with a target and DDR byte lower bound.

This is a capacity/roofline calculation, not an inference benchmark. Optional
QNPUAOT parsing measures stored W4 codes and their scale/zero records; ignored
command, activation and parameter traffic makes the DDR ceiling optimistic.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import struct


def weight_payload(path: Path) -> dict:
    code_bytes = profile_bytes = 0
    count = 0
    with path.open("rb") as stream:
        header = stream.read(192)
        if len(header) != 192 or header[:8] != b"QNPUAOT\0":
            raise ValueError("expected QNPUAOT model package")
        stream.seek(struct.unpack_from("<Q", header, 112)[0])
        for _ in range(struct.unpack_from("<I", header, 96)[0]):
            record = stream.read(112)
            if len(record) != 112:
                raise ValueError("truncated tensor table")
            name = record[:72].split(b"\0",1)[0].decode("utf-8")
            kind = struct.unpack_from("<I", record, 72)[0]
            size = struct.unpack_from("<Q", record, 104)[0]
            if kind == 7:
                code_bytes += size
                count += 1
            elif name.endswith((":scale", ":zero", ":clip")):
                profile_bytes += size
    if not code_bytes:
        raise ValueError("model contains no Direct W4 tensor")
    return dict(path=str(path), linear_tensors=count,
                w4_code_bytes=code_bytes, scale_zero_clip_bytes=profile_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path)
    parser.add_argument("--clock-mhz",type=float,default=200)
    parser.add_argument("--physical-pes",type=int,default=16)
    parser.add_argument("--macs-per-pe",type=int,default=8)
    parser.add_argument("--target-tops",type=float,default=1.5)
    parser.add_argument("--target-tokens-per-second",type=float,default=10)
    parser.add_argument("--axi-bits",type=int,default=64)
    parser.add_argument("--efficiency",type=float,default=.9)
    parser.add_argument("--layers",type=int,default=24)
    parser.add_argument("--kv-heads",type=int,default=2)
    parser.add_argument("--attention-heads",type=int,default=14)
    parser.add_argument("--head-dim",type=int,default=64)
    parser.add_argument("--fp32-fma-per-cycle",type=int,default=1,
                        help="physical shared FMA throughput, not logical request ports")
    parser.add_argument("--attention-mode",choices=("fp32-qk", "matrix-qk"),
                        default="fp32-qk", help="hardware-float reference or legacy integer QK")
    parser.add_argument("--kv-bits",type=int,choices=(4,8,16,32),default=32)
    parser.add_argument("--context",type=int,nargs="+",default=[1024,32768])
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in
           (args.clock_mhz,args.target_tops,args.target_tokens_per_second,args.efficiency)) or args.efficiency > 1:
        parser.error("frequencies, targets and efficiency must be finite and positive; efficiency <= 1")
    if min(args.physical_pes,args.macs_per_pe,args.axi_bits,args.layers,args.kv_heads,
           args.attention_heads,args.fp32_fma_per_cycle,args.head_dim,*args.context) < 1 or args.axi_bits%8:
        parser.error("geometry must be positive and AXI width byte aligned")
    hz = args.clock_mhz*1e6
    macs = args.physical_pes*args.macs_per_pe
    peak = 2*hz*macs/1e12
    required = math.ceil(args.target_tops*1e12/(2*hz))
    result = dict(kind="analytical_capacity_only", clock_mhz=args.clock_mhz,
                  mac_counts_as_ops=2, current_mac_per_cycle=macs,
                  current_peak_tops_w4a8=peak, target_tops=args.target_tops,
                  minimum_mac_per_cycle=required,
                  capacity_target_met=peak>=args.target_tops,
                  ddr_axi_bits=args.axi_bits, efficiency=args.efficiency,
                  actual_inference_test=False, timing_closure_verified=False)
    # GQA reduces K/V storage heads, not the number of query-head dot products.
    # QK and PV each require Hq*D*L MACs/layer. Legacy integer QK uses Matrix;
    # its Complex floor includes PV alone. EXP/SUM/normalization and all stalls
    # are omitted, so these are optimistic compute ceilings.
    fp32_passes = 2 if args.attention_mode == "fp32-qk" else 1
    result["attention_arithmetic_lower_bound"] = [
        dict(context=context, dataflow=args.attention_mode,
             query_heads=args.attention_heads,
             physical_fp32_mac_per_cycle=args.fp32_fma_per_cycle,
             fp32_mac_per_token=(mac_count := args.layers*args.attention_heads*
                                args.head_dim*context*fp32_passes),
             optimistic_tokens_per_second=hz*args.fp32_fma_per_cycle/mac_count,
             minimum_fp32_mac_per_cycle_for_target=math.ceil(
                 mac_count*args.target_tokens_per_second/hz))
        for context in args.context]
    if args.package:
        payload = weight_payload(args.package)
        result["model"] = payload
        weights = payload["w4_code_bytes"]+payload["scale_zero_clip_bytes"]
        record = args.layers*2*args.kv_heads*args.head_dim*args.kv_bits//8
        bandwidth = hz*args.axi_bits/8*args.efficiency
        result["ddr_lower_bound"] = [
            dict(context=context, kv_storage_bits=args.kv_bits,
                 weight_profile_read_bytes=weights,
                 kv_history_read_bytes=context*record,
                 minimum_read_bytes_per_token=weights+context*record,
                 optimistic_tokens_per_second=bandwidth/(weights+context*record),
                 required_payload_bandwidth_bytes_per_second=(weights+context*record)*args.target_tokens_per_second,
                 minimum_axi_bits_at_efficiency=math.ceil(
                     (weights+context*record)*args.target_tokens_per_second*8/(hz*args.efficiency)/64)*64)
            for context in args.context]
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
