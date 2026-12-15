#!/usr/bin/env python3
"""可复现的 Complex 引擎控制/互连子模块 Yosys 6-LUT 综合与静态检查脚本。

严格遵循 docs/NPU设计与验证交接.md §5.2 的通用 6-LUT 综合流程：
- 无组合环（scc -expect 0）
- 无锁存器（$dlatch / $_DLATCH_* / LDCE = 0）
- 无负沿时钟触发器（$_DFF_N* / $_DFFE_N* / $_SDFF_N* / $_ADFF_N* / FD*_1 = 0）
- 统计 $lut 逻辑面积、触发器数、ltp -noff 最长组合路径及节点明细
- 对黑盒算术流水线与大容量 RAM 保持一致处理，确保修改前后同脚本公平对比
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@dataclass
class StructField:
    name: str
    width: int
    lsb: int = 0
    msb: int = 0


@dataclass
class StructDef:
    name: str
    fields: List[StructField] = field(default_factory=list)
    total_width: int = 0

    def field_map(self) -> Dict[str, StructField]:
        return {f.name: f for f in self.fields}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def eval_width_expr(expr: str) -> int:
    expr = expr.strip()
    if ":" not in expr:
        return 1
    hi_s, lo_s = expr.split(":", 1)
    hi = int(eval(hi_s.strip(), {"__builtins__": {}}, {}))
    lo = int(eval(lo_s.strip(), {"__builtins__": {}}, {}))
    return abs(hi - lo) + 1


def parse_packed_structs(sv_texts: List[str]) -> Dict[str, StructDef]:
    """解析包内与模块内的 typedef struct packed 布局（遵循 IEEE 1800 MSB->LSB 顺序）。"""
    structs: Dict[str, StructDef] = {}
    pattern = re.compile(
        r"typedef\s+struct\s+packed\s*\{(.*?)\}\s*(\w+)\s*;",
        flags=re.S,
    )
    for raw in sv_texts:
        txt = strip_comments(raw)
        for body, sname in pattern.findall(txt):
            fields: List[StructField] = []
            for stmt in body.split(";"):
                stmt = stmt.strip()
                if not stmt:
                    continue
                # 支持 logic [H:L] a, b; 或 logic a; 或已知 struct 类型
                m = re.match(
                    r"^(?:logic|bit|reg)(?:\s+signed)?(?:\s*\[([^\]]+)\])?\s+(.+)$",
                    stmt,
                )
                if m:
                    w = eval_width_expr(m.group(1)) if m.group(1) else 1
                    names = [n.strip() for n in m.group(2).split(",") if n.strip()]
                    for n in names:
                        fields.append(StructField(name=n, width=w))
                    continue
                # 嵌套已知 packed struct
                m2 = re.match(r"^(?:\w+::)?(\w+)\s+(.+)$", stmt)
                if m2 and m2.group(1) in structs:
                    w = structs[m2.group(1)].total_width
                    names = [n.strip() for n in m2.group(2).split(",") if n.strip()]
                    for n in names:
                        fields.append(StructField(name=n, width=w))
            total = sum(f.width for f in fields)
            bit_pos = total
            for f in fields:
                bit_pos -= f.width
                f.lsb = bit_pos
                f.msb = bit_pos + f.width - 1
            structs[sname] = StructDef(name=sname, fields=fields, total_width=total)
    return structs


def lower_sv_for_yosys023(
    sv_files: List[pathlib.Path],
    pkg_files: List[pathlib.Path],
    extra_blackboxes: str = "",
) -> str:
    """将 SystemVerilog 源码确定性地降级为 Yosys 0.23 可无告警解析的 SV 代码。

    仅做语法等价变换（不改变任何 RTL 逻辑）：
    1. 移除 package/endpackage/import 及 pkg:: 限定符
    2. 将 typedef struct packed 降级为等宽扁平位向量及精确切片
    3. 将数组结构体端口/信号 (type var [0:N-1]) 降级为扁平二维向量
    4. 将结构体字面量 '{field:val, ...} 展开为按字段顺序拼接的 { ... }
    5. 将 $bits(type_t) 替换为精确常量位宽
    """
    pkg_texts = [p.read_text() for p in pkg_files]
    mod_texts = [p.read_text() for p in sv_files]
    structs = parse_packed_structs(pkg_texts + mod_texts)

    # 提取 package 中的 localparam 供模块内引用
    pkg_localparams: List[str] = []
    for pt in pkg_texts:
        clean_pt = strip_comments(pt)
        for m in re.finditer(r"localparam\s+[^;]+;", clean_pt):
            lp = m.group(0)
            lp = re.sub(r"\b\w+::", "", lp)
            pkg_localparams.append(lp)

    out_chunks: List[str] = []

    def lower_module_text(raw: str) -> str:
        txt = strip_comments(raw)
        # 移除 package / endpackage / import
        txt = re.sub(r"\bpackage\s+\w+\s*;", "", txt)
        txt = re.sub(r"\bendpackage\b", "", txt)
        txt = re.sub(r"\bimport\s+[\w:*]+\s*;", "", txt)
        txt = re.sub(r"\b\w+::", "", txt)

        # 移除 typedef struct packed 定义（后面统一用扁平位宽替换）
        txt = re.sub(
            r"typedef\s+struct\s+packed\s*\{.*?\}\s*\w+\s*;",
            "",
            txt,
            flags=re.S,
        )

        # 替换 $bits(struct_t)
        for sname, sdef in structs.items():
            txt = re.sub(
                rf"\$bits\s*\(\s*{sname}\s*\)",
                str(sdef.total_width),
                txt,
            )

        # 收集变量名 -> (StructDef, array_len or None)
        var_types: Dict[str, Tuple[StructDef, int | None]] = {}

        # 匹配结构体数组端口/声明：
        # input [wire] sname var [0:N-1] 或 sname var [N]
        for sname, sdef in structs.items():
            w = sdef.total_width
            # 1) 数组形式: sname var [0:9] 或 sname var [2]
            arr_pat = re.compile(
                rf"\b(input|output|inout)?\s*(wire|logic)?\s*{sname}\s+(\w+)\s*\[\s*(?:0\s*:\s*(\d+)|(\d+))\s*\]"
            )

            def repl_arr(m: re.Match) -> str:
                direction = (m.group(1) or "").strip()
                vname = m.group(3)
                if m.group(4) is not None:
                    n = int(m.group(4)) + 1
                else:
                    n = int(m.group(5))
                var_types[vname] = (sdef, n)
                total_w = n * w
                prefix = f"{direction} logic " if direction else "logic "
                return f"{prefix}[{total_w - 1}:0] {vname}"

            txt = arr_pat.sub(repl_arr, txt)

            # 2) 标量形式: [input|output] [wire|logic] sname var1 [, var2]
            scalar_pat = re.compile(
                rf"\b(input|output|inout)?\s*(wire|logic)?\s*{sname}\s+(\w+)"
            )

            def repl_scalar(m: re.Match) -> str:
                direction = (m.group(1) or "").strip()
                vname = m.group(3)
                var_types[vname] = (sdef, None)
                prefix = f"{direction} logic " if direction else "logic "
                return f"{prefix}[{w - 1}:0] {vname}"

            txt = scalar_pat.sub(repl_scalar, txt)

        # 展开结构体字面量赋值: var[idx] = '{k:v, ...}; 或 var = '{k:v, ...};
        def expand_struct_literal(m: re.Match) -> str:
            lhs = m.group(1).strip()
            body = m.group(2).strip()
            base_var = re.match(r"(\w+)", lhs).group(1)
            if base_var not in var_types:
                return m.group(0)
            sdef, arr_n = var_types[base_var]
            # 解析 key: value（允许嵌套花括号和括号）
            kv: Dict[str, str] = {}
            parts: List[str] = []
            depth = 0
            cur = []
            for ch in body:
                if ch in "({[":
                    depth += 1
                    cur.append(ch)
                elif ch in ")}]":
                    depth -= 1
                    cur.append(ch)
                elif ch == "," and depth == 0:
                    parts.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
            if cur:
                parts.append("".join(cur).strip())
            for part in parts:
                if ":" in part:
                    k, v = part.split(":", 1)
                    kv[k.strip()] = v.strip()
            ordered_vals = [kv[f.name] for f in sdef.fields]
            concat = "{" + ", ".join(ordered_vals) + "}"
            return f"{lhs} = {concat}"

        txt = re.sub(
            r"(\b\w+(?:\s*\[[^\]]+\])?)\s*=\s*'\{([^;]+)\}",
            expand_struct_literal,
            txt,
        )

        # 展开 var[idx].field 与 var.field
        for vname, (sdef, arr_n) in var_types.items():
            fmap = sdef.field_map()
            sw = sdef.total_width
            if arr_n is not None:
                # 先替换 var[idx].field
                pat_idx_field = re.compile(rf"\b{vname}\s*\[([^\]]+)\]\s*\.(\w+)\b")

                def repl_idx_field(m: re.Match) -> str:
                    idx = m.group(1).strip()
                    fname = m.group(2)
                    f = fmap[fname]
                    return f"{vname}[(({idx})*{sw}) + {f.lsb} +: {f.width}]"

                txt = pat_idx_field.sub(repl_idx_field, txt)

                # 再替换整元素引用 var[idx]（不含 .field，且不在声明中）
                pat_idx_elem = re.compile(rf"\b{vname}\s*\[([^\]]+)\]")

                def repl_idx_elem(m: re.Match) -> str:
                    idx = m.group(1).strip()
                    # 若已经是 +: 或 : 切片则跳过
                    if "+:" in idx or ":" in idx:
                        return m.group(0)
                    return f"{vname}[(({idx})*{sw}) +: {sw}]"

                txt = pat_idx_elem.sub(repl_idx_elem, txt)
            else:
                # 先合并 var.field[hi:lo] 和 var.field[bit]
                pat_field_slice = re.compile(
                    rf"\b{vname}\s*\.(\w+)\s*\[\s*(\d+)\s*(?::\s*(\d+))?\s*\]"
                )

                def repl_field_slice(m: re.Match) -> str:
                    fname = m.group(1)
                    f = fmap[fname]
                    hi = int(m.group(2))
                    if m.group(3) is not None:
                        lo = int(m.group(3))
                        return f"{vname}[{f.lsb + hi}:{f.lsb + lo}]"
                    return f"{vname}[{f.lsb + hi}]"

                txt = pat_field_slice.sub(repl_field_slice, txt)

                pat_field = re.compile(rf"\b{vname}\s*\.(\w+)\b")

                def repl_field(m: re.Match) -> str:
                    fname = m.group(1)
                    f = fmap[fname]
                    if f.width == 1:
                        return f"{vname}[{f.lsb}]"
                    return f"{vname}[{f.msb}:{f.lsb}]"

                txt = pat_field.sub(repl_field, txt)

        # 降级二维 packed array: logic [HI:0][W_HI:0] name;
        packed2d: Dict[str, int] = {}
        pat_2d = re.compile(r"\blogic\s*\[\s*(\d+)\s*:\s*0\s*\]\s*\[\s*(\d+)\s*:\s*0\s*\]\s*(\w+)\s*;")
        def repl_2d(m: re.Match) -> str:
            n = int(m.group(1)) + 1
            w = int(m.group(2)) + 1
            name = m.group(3)
            packed2d[name] = w
            return f"logic [{n * w - 1}:0] {name};"
        txt = pat_2d.sub(repl_2d, txt)
        for name, w in packed2d.items():
            txt = re.sub(
                rf"\b{name}\s*\[\s*([^\]:]+)\s*\]",
                lambda m, _n=name, _w=w: f"{_n}[(({m.group(1).strip()})*{_w}) +: {_w}]",
                txt,
            )

        # 若模块内未定义包常量，在 module 声明后注入包 localparam
        if pkg_localparams:
            inject = "\n  " + "\n  ".join(pkg_localparams) + "\n"
            txt = re.sub(
                r"(module\s+\w+\s*(?:#\s*\(.*?\))?\s*\(.*?\)\s*;)",
                lambda m: m.group(1) + inject,
                txt,
                count=1,
                flags=re.S,
            )

        return txt

    for f in sv_files:
        out_chunks.append(f"// === {f.relative_to(REPO_ROOT)} ===\n")
        out_chunks.append(lower_module_text(f.read_text()))
        out_chunks.append("\n")

    if extra_blackboxes:
        out_chunks.append("// === Blackboxes ===\n")
        out_chunks.append(extra_blackboxes)
        out_chunks.append("\n")

    return "".join(out_chunks)


BLACKBOX_MIXED_FMA = """
module npu_mixed_fma_pipeline #(
  parameter int TAG_WIDTH = 6,
  parameter int FP16_LANES = 1,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
  input wire clk_i, input wire reset_n, input wire clear_i,
  input wire s_valid_i, output wire s_ready_o,
  input wire s_fp16_i,
  input wire [63:0] s_a_i, input wire [63:0] s_b_i, input wire [63:0] s_c_i,
  input wire s_a_i32_i,
  input wire [4:0] s_a_fraction_bits_i,
  input wire [TAG_WIDTH-1:0] s_tag_i,
  output wire m_valid_o, input wire m_ready_i,
  output wire [63:0] m_result_o,
  output wire [TAG_WIDTH-1:0] m_tag_o
);
  logic v_q;
  logic [63:0] d_q;
  logic [TAG_WIDTH-1:0] t_q;
  wire adv = !v_q || m_ready_i;
  assign s_ready_o = adv;
  assign m_valid_o = v_q;
  assign m_result_o = d_q;
  assign m_tag_o = t_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin v_q <= 1'b0; d_q <= 64'd0; t_q <= '0; end
    else if (clear_i) begin v_q <= 1'b0; end
    else if (adv) begin
      v_q <= s_valid_i;
      d_q <= s_a_i ^ s_b_i ^ s_c_i ^ {57'd0, s_fp16_i, s_a_i32_i, s_a_fraction_bits_i};
      t_q <= s_tag_i;
    end
  end
endmodule
"""

BLACKBOX_SHARED_FMA = """
module npu_complex_shared_fma_pipeline #(
  parameter int unsigned PHYSICAL_PIPELINES = 2,
  parameter int unsigned FP16_ELEMENTS = 4,
  parameter bit NATIVE_INPUT_FAST_PATH = 1'b0
) (
  input wire clk_i, input wire reset_n, input wire clear_i, input wire fp16_i,
  input wire [1:0] s_valid_i, output wire [1:0] s_ready_o,
  input wire [127:0] s_a_i, input wire [127:0] s_b_i, input wire [127:0] s_c_i,
  input wire [1:0] s_a_i32_i, input wire [9:0] s_fraction_i, input wire [45:0] s_tag_i,
  output wire [1:0] m_valid_o, input wire [1:0] m_ready_i,
  output wire [127:0] m_result_o, output wire [45:0] m_tag_o
);
  logic [1:0] v_q;
  logic [127:0] d_q;
  logic [45:0] t_q;
  wire [1:0] adv = ~v_q | m_ready_i;
  assign s_ready_o = adv;
  assign m_valid_o = v_q;
  assign m_result_o = d_q;
  assign m_tag_o = t_q;
  for (genvar i = 0; i < 2; i = i + 1) begin : g_stub
    always_ff @(posedge clk_i or negedge reset_n) begin
      if (!reset_n) begin v_q[i] <= 1'b0; d_q[64*i +: 64] <= 64'd0; t_q[23*i +: 23] <= 23'd0; end
      else if (clear_i) begin v_q[i] <= 1'b0; end
      else if (adv[i]) begin
        v_q[i] <= s_valid_i[i];
        d_q[64*i +: 64] <= s_a_i[64*i +: 64] ^ s_b_i[64*i +: 64] ^ s_c_i[64*i +: 64] ^
            {57'd0, fp16_i, s_a_i32_i[i], s_fraction_i[5*i +: 5]};
        t_q[23*i +: 23] <= s_tag_i[23*i +: 23];
      end
    end
  end
endmodule
"""

BLACKBOX_FP32_ADD = """
module npu_fp32_add_pipeline #(
  parameter int TAG_WIDTH = 1
) (
  input wire clk_i, input wire reset_n, input wire clear_i,
  input wire s_valid_i, output wire s_ready_o,
  input wire [31:0] s_lhs_i, input wire [31:0] s_rhs_i,
  input wire [TAG_WIDTH-1:0] s_tag_i,
  output wire m_valid_o, input wire m_ready_i,
  output wire [31:0] m_result_o, output wire [TAG_WIDTH-1:0] m_tag_o
);
  logic v_q;
  logic [31:0] d_q;
  logic [TAG_WIDTH-1:0] t_q;
  wire adv = !v_q || m_ready_i;
  assign s_ready_o = adv;
  assign m_valid_o = v_q;
  assign m_result_o = d_q;
  assign m_tag_o = t_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin v_q <= 1'b0; d_q <= 32'd0; t_q <= '0; end
    else if (clear_i) begin v_q <= 1'b0; end
    else if (adv) begin v_q <= s_valid_i; d_q <= s_lhs_i ^ s_rhs_i; t_q <= s_tag_i; end
  end
endmodule
"""

BLACKBOX_EXP = """
module npu_complex_exp_pipeline #(
  parameter int TAG_WIDTH = 1
) (
  input wire clk_i, input wire reset_n, input wire clear_i,
  input wire s_valid_i, output wire s_ready_o,
  input wire [31:0] s_value_i, input wire [TAG_WIDTH-1:0] s_tag_i,
  output wire m_valid_o, input wire m_ready_i,
  output wire [31:0] m_result_o, output wire [TAG_WIDTH-1:0] m_tag_o
);
  logic v_q;
  logic [31:0] d_q;
  logic [TAG_WIDTH-1:0] t_q;
  wire adv = !v_q || m_ready_i;
  assign s_ready_o = adv && !clear_i;
  assign m_valid_o = v_q && !clear_i;
  assign m_result_o = d_q;
  assign m_tag_o = t_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin v_q <= 1'b0; d_q <= 32'd0; t_q <= '0; end
    else if (clear_i) begin v_q <= 1'b0; end
    else if (adv) begin v_q <= s_valid_i; d_q <= s_value_i; t_q <= s_tag_i; end
  end
endmodule
"""

BLACKBOX_MATH_SEQ = """
module npu_complex_math_seq #(
  parameter bit EXTERNAL_EXP_PIPELINE = 1'b1
) (
  input wire clk_i, input wire reset_n,
  input wire req_valid_i, output wire req_ready_o,
  input wire [3:0] operation_i, input wire [31:0] operand0_i, input wire [31:0] operand1_i,
  output wire rsp_valid_o, input wire rsp_ready_i, output wire [31:0] result_o,
  output wire alu_req_valid_o, input wire alu_req_ready_i,
  output wire [1:0] alu_operation_o, output wire [31:0] alu_operand0_o, output wire [31:0] alu_operand1_o,
  input wire alu_rsp_valid_i, output wire alu_rsp_ready_o, input wire [31:0] alu_rsp_result_i,
  output wire exp_req_valid_o, input wire exp_req_ready_i, output wire [31:0] exp_operand_o,
  input wire exp_rsp_valid_i, output wire exp_rsp_ready_o, input wire [31:0] exp_result_i
);
  logic busy_q, rsp_v_q, alu_v_q, exp_v_q;
  logic [31:0] res_q;
  assign req_ready_o = !busy_q;
  assign rsp_valid_o = rsp_v_q;
  assign result_o = res_q;
  assign alu_req_valid_o = alu_v_q;
  assign alu_operation_o = res_q[1:0];
  assign alu_operand0_o = res_q;
  assign alu_operand1_o = res_q;
  assign alu_rsp_ready_o = 1'b1;
  assign exp_req_valid_o = exp_v_q;
  assign exp_operand_o = res_q;
  assign exp_rsp_ready_o = 1'b1;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) begin busy_q <= 1'b0; rsp_v_q <= 1'b0; alu_v_q <= 1'b0; exp_v_q <= 1'b0; res_q <= 32'd0; end
    else begin
      if (req_valid_i && !busy_q) begin
        busy_q <= 1'b1; alu_v_q <= operation_i[0]; exp_v_q <= operation_i[1];
        res_q <= operand0_i ^ operand1_i;
      end else begin
        if (alu_v_q && alu_req_ready_i) alu_v_q <= 1'b0;
        if (exp_v_q && exp_req_ready_i) exp_v_q <= 1'b0;
        if (alu_rsp_valid_i) begin res_q <= alu_rsp_result_i; rsp_v_q <= 1'b1; end
        if (exp_rsp_valid_i) begin res_q <= exp_result_i; rsp_v_q <= 1'b1; end
        if (rsp_v_q && rsp_ready_i) begin rsp_v_q <= 1'b0; busy_q <= 1'b0; end
      end
    end
  end
endmodule
"""

BLACKBOX_ROUTE_DECODE = """
module npu_complex_route_decode (
  input wire clk_i, input wire reset_n, input wire snapshot_capture_i,
  input wire [7:0] opcode_i, input wire [1631:0] desc_i,
  input wire qact_lut_cache_valid_i, input wire [20:0] qact_lut_cache_params_addr_i,
  output wire [371:0] result_o
);
  logic [371:0] res_q;
  assign result_o = res_q;
  always_ff @(posedge clk_i or negedge reset_n) begin
    if (!reset_n) res_q <= 372'd0;
    else if (snapshot_capture_i) res_q <= {desc_i[342:0], opcode_i, qact_lut_cache_valid_i, qact_lut_cache_params_addr_i[19:0]};
  end
endmodule
"""


TARGETS = {
    "fma_pair_share_8lane": {
        "top": "npu_complex_fma_pair_share",
        "params": {"PHYSICAL_PIPELINES": 8, "LOGICAL_LANES": 8, "NATIVE_INPUT_FAST_PATH": 1},
        "pkgs": [],
        "srcs": [
            "rtl/common/npu_sync_fifo.sv",
            "rtl/engines/complex/arithmetic/npu_complex_fma_pair_share.sv",
        ],
        "blackboxes": BLACKBOX_MIXED_FMA,
    },
    "fma_pair_share_4lane": {
        "top": "npu_complex_fma_pair_share",
        "params": {"PHYSICAL_PIPELINES": 2, "LOGICAL_LANES": 4, "NATIVE_INPUT_FAST_PATH": 1},
        "pkgs": [],
        "srcs": [
            "rtl/common/npu_sync_fifo.sv",
            "rtl/engines/complex/arithmetic/npu_complex_fma_pair_share.sv",
        ],
        "blackboxes": BLACKBOX_MIXED_FMA,
    },
    "arithmetic_fabric_8lane": {
        "top": "npu_complex_arithmetic_fabric",
        "params": {"ONLINE_LANES": 8, "NATIVE_FMA_FAST_PATH": 1},
        "pkgs": [
            "rtl/engines/complex/control/npu_complex_route_decode_pkg.sv",
            "rtl/engines/complex/memory/npu_complex_l1_route_pkg.sv",
            "rtl/engines/complex/arithmetic/npu_complex_fma_lane_pkg.sv",
            "rtl/engines/complex/npu_complex_engine_partition_pkg.sv",
        ],
        "srcs": [
            "rtl/common/npu_sync_fifo.sv",
            "rtl/engines/complex/arithmetic/npu_complex_fma_pair_share.sv",
            "rtl/engines/complex/arithmetic/npu_complex_fma_pair_pipeline.sv",
            "rtl/engines/complex/arithmetic/npu_complex_arithmetic_fabric.sv",
        ],
        "blackboxes": BLACKBOX_MIXED_FMA + BLACKBOX_SHARED_FMA + BLACKBOX_FP32_ADD,
    },
    "l1_fabric": {
        "top": "npu_complex_l1_fabric",
        "params": {},
        "pkgs": [
            "rtl/engines/complex/control/npu_complex_route_decode_pkg.sv",
            "rtl/engines/complex/memory/npu_complex_l1_route_pkg.sv",
            "rtl/engines/complex/npu_complex_engine_partition_pkg.sv",
        ],
        "srcs": [
            "rtl/common/npu_sync_fifo.sv",
            "rtl/engines/complex/memory/npu_complex_stream_l1_router.sv",
            "rtl/engines/complex/memory/npu_complex_l1_request_mux.sv",
            "rtl/engines/complex/memory/npu_complex_l1_fabric.sv",
        ],
        "blackboxes": "",
    },
    "math_dispatch": {
        "top": "npu_complex_math_dispatch",
        "params": {},
        "pkgs": [
            "rtl/engines/complex/arithmetic/npu_complex_math_seq_pkg.sv",
        ],
        "srcs": [
            "rtl/common/npu_sync_fifo.sv",
            "rtl/engines/complex/arithmetic/npu_complex_math_dispatch.sv",
        ],
        "blackboxes": BLACKBOX_FP32_ADD + BLACKBOX_EXP + BLACKBOX_MATH_SEQ,
    },
    "task_router": {
        "top": "npu_complex_task_router",
        "params": {},
        "pkgs": [
            "rtl/engines/npu_engine_pkg.sv",
            "rtl/engines/complex/control/npu_complex_route_decode_pkg.sv",
            "rtl/engines/complex/memory/npu_complex_l1_route_pkg.sv",
            "rtl/engines/complex/npu_complex_engine_partition_pkg.sv",
        ],
        "srcs": [
            "rtl/engines/complex/control/npu_complex_task_router.sv",
        ],
        "blackboxes": BLACKBOX_ROUTE_DECODE,
    },
}


def parse_yosys_report(log: str, top: str) -> dict:
    """解析 Yosys stat、scc、锁存器、负沿触发器与 ltp -noff 报告。"""
    cells: Dict[str, int] = {}
    in_cells = False
    for line in log.splitlines():
        if f"=== {top} ===" in line:
            in_cells = False
        if "Number of cells:" in line:
            in_cells = True
            continue
        if in_cells:
            m = re.match(r"^\s{4,}(\S+)\s+(\d+)\s*$", line)
            if m:
                cells[m.group(1)] = int(m.group(2))
            elif line.strip() == "":
                in_cells = False

    latches = sum(
        v
        for k, v in cells.items()
        if any(tok in k.upper() for tok in ("DLATCH", "LDCE", "LATCH"))
    )
    # 检查负沿时钟触发器：$_DFF_N*, $_DFFE_N*, $_SDFF_N*, $_SDFFE_N*, $_ADFF_N*, FD*_1
    negedge_ffs = sum(
        v
        for k, v in cells.items()
        if re.match(r"^\$_(?:S|A)?DFFE?_N", k) or re.match(r"^FD[A-Z]+_1$", k)
    )
    total_ffs = sum(
        v
        for k, v in cells.items()
        if re.match(r"^\$_(?:S|A)?DFFE?_", k) or k in ("$dff", "$dffe", "$adff", "$sdff")
    )
    lut_count = cells.get("$lut", 0)

    scc_ok = "Found and expected 0 SCCs." in log
    ltp_loops = re.findall(r"Warning: Detected loop at .+", log)

    ltp_len = -1
    ltp_path: List[str] = []
    m_ltp = re.search(
        rf"Longest topological path in {re.escape(top)} \(length=(\d+)\):(.*?)(?:\n\n|\nWarnings:|\nEnd of script\.)",
        log,
        flags=re.S,
    )
    if m_ltp:
        ltp_len = int(m_ltp.group(1))
        ltp_path = [ln.strip() for ln in m_ltp.group(2).strip().splitlines() if ln.strip()]

    return {
        "top": top,
        "lut6": lut_count,
        "ff": total_ffs,
        "latches": latches,
        "negedge_ff": negedge_ffs,
        "scc_zero": scc_ok,
        "ltp_loop_warnings": len(ltp_loops),
        "ltp_length": ltp_len,
        "ltp_path": ltp_path,
        "cells": cells,
    }


def run_target(name: str, cfg: dict, work_dir: pathlib.Path) -> dict:
    tdir = work_dir / name
    tdir.mkdir(parents=True, exist_ok=True)
    pkgs = [REPO_ROOT / p for p in cfg["pkgs"]]
    srcs = [REPO_ROOT / s for s in cfg["srcs"]]
    sv_code = lower_sv_for_yosys023(srcs, pkgs, cfg.get("blackboxes", ""))
    sv_path = tdir / "design.sv"
    sv_path.write_text(sv_code)

    top = cfg["top"]
    chparam_line = ""
    if cfg["params"]:
        pargs = " ".join(f"-set {k} {v}" for k, v in cfg["params"].items())
        chparam_line = f"chparam {pargs} {top}\n"

    ys_script = f"""read_verilog -sv {sv_path}
{chparam_line}hierarchy -check -top {top}
proc
flatten
opt
fsm
opt
memory -nomap
check -assert
scc -expect 0
techmap
opt
abc -lut 6
clean
check -assert
scc -expect 0
stat
ltp -noff
write_json {tdir / 'mapped.json'}
"""
    ys_path = tdir / "synth.ys"
    ys_path.write_text(ys_script)

    proc = subprocess.run(
        ["yosys", "-s", str(ys_path)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    log = proc.stdout + "\n" + proc.stderr
    (tdir / "yosys.log").write_text(log)
    if proc.returncode != 0:
        tail = "\n".join(log.splitlines()[-30:])
        raise RuntimeError(f"Yosys failed on {name} (rc={proc.returncode}):\n{tail}")
    res = parse_yosys_report(log, top)
    res["target"] = name
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Complex 控制子模块 Yosys 6-LUT 综合评估")
    parser.add_argument(
        "--targets",
        nargs="*",
        default=list(TARGETS.keys()),
        help="待综合的目标名列表",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / ".work/yosys_complex_eval"),
        help="输出日志与网表目录",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="可选：保存汇总 JSON 路径",
    )
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for t in args.targets:
        if t not in TARGETS:
            print(f"未知目标: {t}", file=sys.stderr)
            return 2
        res = run_target(t, TARGETS[t], out_dir)
        results.append(res)
        print(
            f"[{t:24s}] LUT6={res['lut6']:5d}  FF={res['ff']:4d}  "
            f"LTP={res['ltp_length']:2d}  SCC0={res['scc_zero']}  "
            f"LATCH={res['latches']}  NEGFF={res['negedge_ff']}  "
            f"LTP_LOOPS={res['ltp_loop_warnings']}"
        )

    if args.json_out:
        pathlib.Path(args.json_out).write_text(
            json.dumps(results, indent=2, ensure_ascii=False)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
