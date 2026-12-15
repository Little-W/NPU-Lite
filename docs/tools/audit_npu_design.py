#!/usr/bin/env python3
"""Collect source declarations and check specification interfaces without elaboration.

This is a declaration/coverage check, not RTL functional verification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'core': 'rtl/top/npu_single_core_top.sv',
    'cluster': 'rtl/top/npu_single_core_engines.sv',
    'scheduler': 'rtl/control/scheduler/npu_task_scheduler.sv',
    'frontend': 'rtl/control/frontend/npu_cmd_frontend.sv',
    'sequencer': 'rtl/control/frontend/npu_program_sequencer.sv',
    'descriptor': 'rtl/control/frontend/npu_external_desc_loader.sv',
    'lsc': 'rtl/control/system/npu_lsc.sv',
    'l1': 'rtl/memory/npu_l1buf.sv',
    'mif': 'rtl/memory/npu_axi_mif_master.sv',
    'matrix': 'rtl/engines/matrix/npu_matrix_engine.sv',
    'array': 'rtl/engines/matrix/array/npu_reconfigurable_matrix_vector_array.sv',
    'complex': 'rtl/engines/complex/npu_complex_engine.sv',
    'soc': 'soc/rtl/integration/npu_rv64_soc_top.sv',
}

def declarations(path: Path) -> dict:
    raw = path.read_text()
    source = re.sub(r'/\*.*?\*/|//[^\n]*', '', raw, flags=re.S)
    start = re.search(r'\bmodule\s+' + re.escape(path.stem) + r'\b', source)
    if start is None:
        raise ValueError(f'module declaration missing: {path}')
    source = source[start.start():]
    header = source[:source.index('\n);')]
    ports = []
    for line in header.splitlines():
        match = re.match(r'\s*(input|output|inout)\s+(.+?)\s+([A-Za-z_]\w*)\s*,?\s*$', line)
        if match:
            ports.append({'name': match[3], 'direction': match[1],
                          'declaration': match[2].strip()})
    params = []
    for match in re.finditer(r'\bparameter\s+(.+?)\s+(\w+)\s*=\s*([^,\n]+)', header):
        params.append({'name': match[2], 'type': match[1].strip(), 'default': match[3].strip()})
    return {'path': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(raw.encode()).hexdigest(),
            'ports': ports, 'parameters': params}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-core-ports', action='store_true')
    parser.add_argument('--check-instruction-fields', action='store_true')
    parser.add_argument('--check-reviewed-ports', action='store_true')
    args = parser.parse_args()
    data = {name: declarations(ROOT / path) for name, path in SOURCES.items()}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    for name, item in data.items():
        print(f"{name}: {len(item['ports'])} ports, {len(item['parameters'])} parameters")
    if args.check_core_ports:
        spec = (ROOT / 'docs/NPU 指令与硬件架构设计 Spec.md').read_text()
        chapter = spec.split('## 5. NPU 顶层接口定义', 1)[1].split('## 6.', 1)[0]
        table_names = set(re.findall(r'^\| `([A-Za-z_]\w*)` \|', chapter, re.M))
        missing = [p['name'] for p in data['core']['ports'] if p['name'] not in table_names]
        print('Missing top-level port table rows:', missing)
        if missing:
            raise SystemExit(1)
    if args.check_instruction_fields:
        spec = (ROOT / 'docs/NPU 指令与硬件架构设计 Spec.md').read_text()
        table = spec.split('### 6.6 指令总表', 1)[1].split('#### 6.6.1', 1)[0]
        numbers = [int(x) for x in re.findall(r'^\| `(\d+)` \|', table, re.M)]
        if len(numbers) != 57 or set(numbers) != set(range(57)):
            raise SystemExit('instruction table does not uniquely cover fields 0..56')
        print('Instruction table field coverage 0..56: PASS (encoding behavior not checked)')
    if args.check_reviewed_ports:
        spec = (ROOT / 'docs/NPU 指令与硬件架构设计 Spec.md').read_text()
        sections = {
            'frontend': ('### 7.2 模块级信号', '### 7.3'),
            'sequencer': ('模块接口方向以 Program Sequencer 为参照。', '#### 7.8.1'),
            'descriptor': ('模块端口按 loader 边界逐项定义：', '#### 7.9.1'),
        }
        errors = []
        for name, (begin, end) in sections.items():
            body = spec.split(begin, 1)[1].split(end, 1)[0]
            rows = {}
            for row in re.findall(r'^\| `([A-Za-z_]\w*)` \| (Input|Output) \| ([^ |]+) \|', body, re.M):
                rows[row[0]] = (row[1].lower(), row[2])
            for port in data[name]['ports']:
                decl = port['declaration']
                match = re.search(r'\[(\d+):0\]', decl)
                width = str(int(match.group(1)) + 1) if match else '1'
                actual = (port['direction'], width)
                if rows.get(port['name']) != actual:
                    errors.append(f"{name}.{port['name']}: RTL {actual}, spec {rows.get(port['name'])}")
            extra = sorted(set(rows) - {p['name'] for p in data[name]['ports']})
            if extra:
                errors.append(f'{name}: spec rows not found in RTL: {extra}')
            if any(len(re.match(r'^\| (.*) \|$', line).group(1).split(' | ')) != 6
                   for line in body.splitlines()
                   if re.match(r'^\| `([A-Za-z_]\w*)` \|', line)):
                errors.append(f'{name}: interface row must have six columns')
        print('Reviewed CFE / Sequencer / descriptor-loader port direction+width coverage: ' +
              ('PASS' if not errors else 'FAIL'))
        for error in errors:
            print('  ' + error)
        if errors:
            raise SystemExit(1)

if __name__ == '__main__':
    main()
