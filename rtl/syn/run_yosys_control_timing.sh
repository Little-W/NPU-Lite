#!/usr/bin/env bash
# 控制层核心模块与公共组件 Yosys 6-LUT 时序/面积综合基准脚本（严格遵循《NPU设计与验证交接》§5.2）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/.work/yosys_control_timing}"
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

run_yosys_target() {
  local name="$1"
  local top="$2"
  local design_v="$3"
  local chparam_cmd="$4"
  local log_file="${OUT_DIR}/${name}.log"

  echo "=== Running Yosys §5.2 benchmark: ${name} (top=${top}) ==="
  "${YOSYS_BIN}" -q -l "${log_file}" -p "
read_verilog ${design_v}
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

stat_idx = text.rfind("Printing statistics.")
stat_block = text[stat_idx:] if stat_idx != -1 else text

lut_count = 0
ff_count = 0
latch_count = 0
negedge_ff_count = 0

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
        elif "DLATCH" in cell.upper() or "$dlatch" in cell.lower():
            latch_count += cnt
        elif "DFF" in cell.upper() or "SDFF" in cell.upper():
            ff_count += cnt
            if re.match(r"^\$_S?DFFE?C?E?_N", cell):
                negedge_ff_count += cnt

ltp_m = re.search(
    r"Longest topological path in .*? \(length=(\d+)\):([\s\S]*?)(?:\n\n|Warnings:|End of script)",
    stat_block,
)
ltp_len = int(ltp_m.group(1)) if ltp_m else -1
ltp_start = ""
ltp_end = ""
if ltp_m:
    lines = [l.strip() for l in ltp_m.group(2).strip().splitlines() if l.strip()]
    if lines:
        ltp_start = lines[0]
        ltp_end = lines[-1]

print(
    f"[{name}] check=PASS scc=0 latches={latch_count} negedge_ff={negedge_ff_count} "
    f"ff={ff_count} lut6={lut_count} ltp_noff={ltp_len}"
)
if ltp_start:
    print(f"  path_start: {ltp_start}")
    print(f"  path_end  : {ltp_end}")

if latch_count != 0 or negedge_ff_count != 0:
    print(
        f"ERROR: [{name}] violated §5.2 constraint (latches={latch_count}, negedge_ff={negedge_ff_count})",
        file=sys.stderr,
    )
    sys.exit(2)
PYEOF
}

build_scheduler_v() {
  local out_v="${OUT_DIR}/scheduler_design.v"
  "${SV2V_BIN}" -DSYNTHESIS \
    "${REPO_ROOT}/rtl/npu_rtl_pkg.sv" \
    "${REPO_ROOT}/rtl/common/npu_sync_sdp_ram.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_desc_decode_pkg.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_complex_desc_decode.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_desc_decode.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/npu_task_scheduler_pkg.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/npu_task_scheduler_partition_pkg.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_event_table_sync.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_task_cmd_sync_mem.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_task_desc_sync_mem.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_scheduler_status_ram.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_scheduler_result_ram.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/storage/npu_scheduler_result_store.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/admission/npu_task_event_admission_check.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/admission/npu_task_event_write_arbiter.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/admission/npu_task_scheduler_event_admission.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/dispatch/npu_task_scheduler_oldest_scan.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/dispatch/npu_task_scheduler_dispatch_scan.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/dispatch/npu_task_scheduler_dispatch_frontend.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/lifecycle/npu_task_engine_completion.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/lifecycle/npu_task_fence_scan.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/lifecycle/npu_task_result_readback.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/lifecycle/npu_task_scheduler_control_transaction.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/lifecycle/npu_task_scheduler_lifecycle.sv" \
    "${REPO_ROOT}/rtl/control/scheduler/npu_task_scheduler.sv" \
    > "${out_v}"
  echo "${out_v}"
}

build_decode_v() {
  local out_v="${OUT_DIR}/inline_decode_design.v"
  "${SV2V_BIN}" -DSYNTHESIS \
    "${REPO_ROOT}/rtl/npu_rtl_pkg.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_desc_decode_pkg.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_complex_desc_decode.sv" \
    "${REPO_ROOT}/rtl/control/frontend/npu_inline_desc_decode.sv" \
    > "${out_v}"
  echo "${out_v}"
}

build_lsc_v() {
  local out_v="${OUT_DIR}/lsc_design.v"
  "${SV2V_BIN}" -DSYNTHESIS \
    "${REPO_ROOT}/rtl/npu_rtl_pkg.sv" \
    "${REPO_ROOT}/rtl/control/system/npu_numeric_monitor.sv" \
    "${REPO_ROOT}/rtl/control/system/npu_lsc.sv" \
    > "${out_v}"
  echo "${out_v}"
}

build_common_v() {
  local out_v="${OUT_DIR}/common_design.v"
  "${SV2V_BIN}" -DSYNTHESIS \
    "${REPO_ROOT}/rtl/common/npu_unsigned_round_shift.sv" \
    "${REPO_ROOT}/rtl/top/interconnect/npu_write_event_pkg.sv" \
    "${REPO_ROOT}/rtl/top/interconnect/npu_matrix_write_hazard.sv" \
    > "${out_v}"
  echo "${out_v}"
}

case "${TARGETS}" in
  decode)
    V_FILE="$(build_decode_v)"
    run_yosys_target "inline_desc_decode" "npu_inline_desc_decode" "${V_FILE}" ""
    ;;
  event_admission)
    V_FILE="$(build_scheduler_v)"
    run_yosys_target "event_admission" "npu_task_scheduler_event_admission" "${V_FILE}" ""
    ;;
  dispatch_frontend)
    V_FILE="$(build_scheduler_v)"
    run_yosys_target "dispatch_frontend" "npu_task_scheduler_dispatch_frontend" "${V_FILE}" ""
    ;;
  lifecycle)
    V_FILE="$(build_scheduler_v)"
    run_yosys_target "lifecycle" "npu_task_scheduler_lifecycle" "${V_FILE}" ""
    ;;
  control_transaction)
    V_FILE="$(build_scheduler_v)"
    run_yosys_target "control_transaction" "npu_task_scheduler_control_transaction" "${V_FILE}" ""
    ;;
  scheduler)
    V_FILE="$(build_scheduler_v)"
    run_yosys_target "task_scheduler_4s16e" "npu_task_scheduler" "${V_FILE}" \
      "chparam -set TASK_SLOTS 4 -set EVENT_COUNT 16 npu_task_scheduler"
    ;;
  lsc)
    V_FILE="$(build_lsc_v)"
    run_yosys_target "lsc" "npu_lsc" "${V_FILE}" ""
    ;;
  common)
    V_FILE="$(build_common_v)"
    run_yosys_target "unsigned_round_shift" "npu_unsigned_round_shift" "${V_FILE}" ""
    run_yosys_target "matrix_write_hazard" "npu_matrix_write_hazard" "${V_FILE}" ""
    ;;
  all)
    V_DEC="$(build_decode_v)"
    run_yosys_target "inline_desc_decode" "npu_inline_desc_decode" "${V_DEC}" ""
    V_SCH="$(build_scheduler_v)"
    run_yosys_target "event_admission" "npu_task_scheduler_event_admission" "${V_SCH}" ""
    run_yosys_target "dispatch_frontend" "npu_task_scheduler_dispatch_frontend" "${V_SCH}" ""
    run_yosys_target "lifecycle" "npu_task_scheduler_lifecycle" "${V_SCH}" ""
    run_yosys_target "control_transaction" "npu_task_scheduler_control_transaction" "${V_SCH}" ""
    V_LSC="$(build_lsc_v)"
    run_yosys_target "lsc" "npu_lsc" "${V_LSC}" ""
    V_COM="$(build_common_v)"
    run_yosys_target "unsigned_round_shift" "npu_unsigned_round_shift" "${V_COM}" ""
    run_yosys_target "matrix_write_hazard" "npu_matrix_write_hazard" "${V_COM}" ""
    ;;
  *)
    echo "Usage: $0 [all|decode|event_admission|dispatch_frontend|lifecycle|control_transaction|scheduler|lsc|common]" >&2
    exit 1
    ;;
esac
