# Target software layout

- `bsp/` is the byte-identical Alkaid bare-metal BSP snapshot.
- `npu_sources.mk` references the repository's canonical `driver/` sources.
- `apps/tiny_aot/` reserves the first system test application location.

The upstream `bsp.mk` is retained as provenance and is not the final SOC build
entry. Its `BinToMem.py` variable is unused and points to a file absent from the
pinned upstream commit. The new SOC application makefile should call
`SOC/tools/split_memory.sh` explicitly and reserve a 256-byte-aligned DTCM DMA
arena in a derived linker script.

`bsp/include/npu_soc.h` defines the full 64-bit physical NPU aperture, native
command response/status addresses, L1BUF base, and the four RV64 command alias
registers. A target implementation of the canonical driver's
`submit_fixed_burst` callback must split its even 2--16 beat input into command
pairs and issue `WORD0`, `WORD1`, `SUBMIT=1` for each pair. Canonical driver
offsets remain relative to `NPU_SOC_BASE_ADDR`; command responses continue to
come from native address `0x9002_0008`.
