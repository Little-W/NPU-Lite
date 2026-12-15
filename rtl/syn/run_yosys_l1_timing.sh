#!/usr/bin/env bash
# L1BUF 与兼容仲裁器 Yosys 6-LUT 时序/面积综合基准脚本（严格遵循《NPU设计与验证交接》§5.2）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/.work/yosys_l1_timing}"
TARGETS="${1:-all}"

SV2V_BIN="${SV2V_BIN:-$(command -v sv2v || true)}"
if [[ -z "${SV2V_BIN}" && -x /tmp/sv2v_bin/sv2v-Linux/sv2v ]]; then
  SV2V_BIN="/tmp/sv2v_bin/sv2v-Linux/sv2v"
fi
if [[ -z "${SV2V_BIN}" ]]; then
  echo "ERROR: sv2v not found in PATH or /tmp/sv2v_bin/sv2v-Linux/sv2v" >&2
  exit 1
fi
YOSYS_BIN="${YOSYS_BIN:-$(command -v yosys || true)}"
if [[ -z "${YOSYS_BIN}" ]]; then
  echo "ERROR: yosys not found in PATH" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

L1BUF_SRC="${L1BUF_SRC:-${REPO_ROOT}/rtl/memory/npu_l1buf.sv}"
ARBITER_SRC="${ARBITER_SRC:-${REPO_ROOT}/rtl/memory/npu_l1_bank_arbiter.sv}"
READ_PORT_SRC="${READ_PORT_SRC:-${REPO_ROOT}/rtl/memory/npu_l1_bank_read_port.sv}"
DESIGN_V="${OUT_DIR}/l1_design.v"

"${SV2V_BIN}" -DSYNTHESIS -DNPU_L1_EXTERNAL_BANK \
  "${REPO_ROOT}/rtl/npu_rtl_pkg.sv" \
  "${REPO_ROOT}/rtl/common/npu_sync_fifo.sv" \
  "${SCRIPT_DIR}/npu_l1buf_bank_bb.sv" \
  "${ARBITER_SRC}" \
  "${READ_PORT_SRC}" \
  "${L1BUF_SRC}" \
  > "${DESIGN_V}"

run_target() {
  local name="$1"
  local top="$2"
  local chparam_cmd="$3"
  local log_file="${OUT_DIR}/${name}.log"

  echo "=== Running Yosys §5.2 benchmark: ${name} (top=${top}) ==="
  "${YOSYS_BIN}" -q -l "${log_file}" -p "
read_verilog ${DESIGN_V}
${chparam_cmd}
hierarchy -check -top ${top}
proc
opt_expr
opt_clean
check -assert
memory -nomap
opt -full
flatten
opt -full
check -assert
scc -expect 0
techmap
opt -fast
abc -lut 6
opt_clean
stat
ltp -noff
"

  python3 - "${name}" "${log_file}" <<'PYEOF'
import re, sys

name, log_path = sys.argv[1], sys.argv[2]
with open(log_path, "r", encoding="utf-8", errors="replace") as f:
    text = f.read()

# 解析 stat 段
stat_idx = text.rfind("Printing statistics.")
stat_block = text[stat_idx:] if stat_idx != -1 else text

lut_count = 0
ff_count = 0
latch_count = 0
negedge_ff_count = 0
sram_bb_count = 0

in_cells = False
for line in stat_block.splitlines():
    if "Number of cells:" in line:
        in_cells = True
        continue
    if in_cells:
        if not line.strip() or line.startswith("===") or "Executing LTP" in line:
            in_cells = False
            continue
        m = re.match(r"^\s+(\S+)\s+(\d+)\s*$", line)
        if not m:
            continue
        cell, cnt = m.group(1), int(m.group(2))
        if cell == "$lut":
            lut_count += cnt
        elif cell == "npu_l1buf_bank":
            sram_bb_count += cnt
        elif "DLATCH" in cell.upper() or "$dlatch" in cell.lower():
            latch_count += cnt
        elif "DFF" in cell.upper() or "SDFF" in cell.upper():
            ff_count += cnt
            # Yosys 标准单比特触发器命名：$_DFF_N..., $_DFFE_N..., $_SDFF_N..., $_SDFFE_N..., $_SDFFCE_N...
            # 紧跟在最后一个下划线前的第一个极性字符为时钟沿：P=正沿，N=负沿
            if re.match(r"^\$_S?DFFE?C?E?_N", cell):
                negedge_ff_count += cnt

ltp_m = re.search(r"Longest topological path in .*? \(length=(\d+)\):([\s\S]*?)(?:\n\n|Warnings:|End of script)", stat_block)
ltp_len = int(ltp_m.group(1)) if ltp_m else -1
ltp_start = ""
ltp_end = ""
if ltp_m:
    lines = [l.strip() for l in ltp_m.group(2).strip().splitlines() if l.strip()]
    if lines:
        ltp_start = lines[0]
        ltp_end = lines[-1]

print(f"[{name}] check=PASS scc=0 latches={latch_count} negedge_ff={negedge_ff_count} "
      f"sram_bb={sram_bb_count} ff={ff_count} lut6={lut_count} ltp_noff={ltp_len}")
if ltp_start:
    print(f"  path_start: {ltp_start}")
    print(f"  path_end  : {ltp_end}")

if latch_count != 0 or negedge_ff_count != 0:
    print(f"ERROR: [{name}] violated §5.2 constraint (latches={latch_count}, negedge_ff={negedge_ff_count})", file=sys.stderr)
    sys.exit(2)
PYEOF
}

case "${TARGETS}" in
  arbiter)
    run_target "arbiter" "npu_l1_bank_arbiter" \
      "chparam -set CLIENTS 17 -set ROW_W 12 -set PANEL_CHUNKS 2 -set PANEL_BLOCKS_BOTH 0 npu_l1_bank_arbiter"
    ;;
  read_port)
    run_target "read_port" "npu_l1_bank_read_port" \
      "chparam -set DATA_W 512 -set BANKS 16 -set L1_BYTES 2097152 npu_l1_bank_read_port"
    ;;
  l1buf)
    run_target "l1buf" "npu_l1buf" \
      "chparam -set L1_BYTES 2097152 -set BANKS 4 -set CLIENTS 6 -set PANEL_LANES 32 -set NATIVE_READ_ENABLE 1 -set NATIVE_READ_DATA_W 256 npu_l1buf"
    ;;
  all)
    run_target "arbiter" "npu_l1_bank_arbiter" \
      "chparam -set CLIENTS 17 -set ROW_W 12 -set PANEL_CHUNKS 2 -set PANEL_BLOCKS_BOTH 0 npu_l1_bank_arbiter"
    run_target "read_port" "npu_l1_bank_read_port" \
      "chparam -set DATA_W 512 -set BANKS 16 -set L1_BYTES 2097152 npu_l1_bank_read_port"
    run_target "l1buf" "npu_l1buf" \
      "chparam -set L1_BYTES 2097152 -set BANKS 4 -set CLIENTS 6 -set PANEL_LANES 32 -set NATIVE_READ_ENABLE 1 -set NATIVE_READ_DATA_W 256 npu_l1buf"
    ;;
  *)
    echo "Usage: $0 [all|arbiter|read_port|l1buf]" >&2
    exit 1
    ;;
esac
