# Third-party notices

This file records the license notices found in the pinned Alkaid source
snapshot. Original copyright and license headers are retained byte-for-byte in
the copied files. The upstream repository has no root `LICENSE` file, so a file
without an explicit header must not be assumed to inherit a repository-wide
license. `LICENSE_AUDIT.tsv` records the mechanical per-file classification.

## MIT License text in Alkaid RTL

Most copied Alkaid CPU, AXI fabric, memory, and SoC RTL contains a complete MIT
License notice and copyright for Yusen Wang. The full notice remains at the top
of every classified source file.

## Solderpad Hardware License 0.51

The advanced timer, GPIO, APB I2C wrapper, SPI master, and UART RTL derived from
ETH Zurich, the University of Bologna, and Nuclei System Technology contains a
Solderpad Hardware License, Version 0.51 notice. See the header of each affected
file under `soc/rtl/alkaid/perip/` and <http://solderpad.org/licenses/SHL-0.51>.

## OpenCores I2C notice

The following files retain the Richard Herveille/OpenCores copyright,
redistribution condition, and disclaimer in their headers:

- `soc/rtl/alkaid/perip/apb_i2c/i2c_master_bit_ctrl.v`
- `soc/rtl/alkaid/perip/apb_i2c/i2c_master_byte_ctrl.v`
- `soc/rtl/alkaid/perip/apb_i2c/i2c_master_defines.v`

## Apache License 2.0

`soc/rtl/alkaid/memory/e203_clkgate.v` contains the Apache License 2.0 notice
and Nuclei System Technology copyright. The full notice is retained in that
file.

## RISC-V encoding header

`soc/sw/bsp/include/encoding.h` declares SPDX `BSD-3-Clause`, copyright RISC-V
International, and identifies its riscv-opcodes generation revision. Its header
is retained.

## ChaN xprintf

`soc/sw/bsp/lib/xprintf.c` and its companion header contain ChaN's notice:
use, modification, and redistribution are permitted under the user's
responsibility, and source redistribution must retain the copyright notice.
The original notice is retained.

## Files without an explicit recognized license header

The mechanical audit also marks copied files for which no MIT, Solderpad,
OpenCores, Apache-2.0, BSD-3-Clause, or ChaN notice was recognized. Because the
upstream root has no license, provenance alone does not resolve redistribution
rights for these files. Review `LICENSE_AUDIT.tsv` and obtain project-owner
confirmation before external redistribution. This extraction is kept inside
the existing project workspace for integration work.

## Excluded license domains

Benchmark suites, UVM, Spike/riscv-dv, full RT-Thread, tool package submodules,
Apache TVM, and Qwen host runtime were not copied into `soc/`. Their licenses
therefore do not form part of this extraction stage.
