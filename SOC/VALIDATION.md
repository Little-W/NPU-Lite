# Extraction-stage validation

Validation was run in the isolated worktree on 2026-09-06 with Verilator
5.040. No Vivado command was run.

## Passing checks

```text
make -C SOC manifest-check       PASS (136/136 upstream files)
make -C SOC filelist-check       PASS (3 repository-relative file lists)
make -C SOC npu-source-guard     PASS
make -C SOC lint-alkaid          PASS (no Verilator errors)
make -C SOC lint-integration     PASS (no Verilator errors)
git diff --cached --check        PASS
```

The integrated lint elaborated 191 modules from about 325 MB of parsed source
and completed in about 5.6 seconds on one Verilator thread.

## Remaining lint warnings

Integrated lint completed with 37 warnings:

| Verilator class | Count | Source/status |
| --- | ---: | --- |
| `PINMISSING` | 7 | Two unconnected OM3 clock/reset outputs in pinned Alkaid top; five canonical NPU top connections missing at repository base commit |
| `GENUNNAMED` | 9 | Pinned Alkaid enhanced BPU generate blocks |
| `VARHIDDEN` | 2 | Pinned Alkaid dispatch local names |
| `WIDTHEXPAND` | 11 | Primarily 32-bit low-address constants/PLIC data extended on RV64 |
| `WIDTHTRUNC` | 7 | UART FIFO parameters, AXI size constants, IFU index and PLIC low-word access |
| `SYNCASYNCNET` | 1 | Pinned Alkaid reset usage |

The five canonical NPU warnings are existing top/module interface drift at the
worktree base commit: `npu_complex_engine.external_write_hazard_i`, its two
write-intent outputs, and two `npu_l1buf` pending-write outputs are absent from
their parent instance connections. They are outside the copied SOC snapshot and
should be fixed or consumed by the canonical NPU integration before executable
simulation, especially the unconnected complex-engine input.

Warnings remain visible because the build uses `-Wno-fatal` rather than hiding
warning classes. The extraction stage accepts no errors; the executable stage
should reduce the relevant interface and RV64 width warnings before treating
lint as a zero-warning gate.

Pinned upstream files retain their historical trailing whitespace to preserve
their SHA-256. `SOC/.gitattributes` disables whitespace diagnostics only for
those exact snapshot paths; locally authored integration and documentation
files remain covered by `git diff --check`.

## Functional work still required

- CPU single-beat store to NPU FIXED2 command bridge;
- DTCM linker carve-out and tiny static-AOT bare-metal application;
- active Verilator testbench for `npu_rv64_soc_top`;
- NPU IRQ integration into an expanded PLIC;
- NPU DMA routing beyond DTCM and deterministic invalid-address responses;
- cache-maintenance contract before CPU DCache is enabled.
