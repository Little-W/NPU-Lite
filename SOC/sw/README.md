# Target software layout

- `bsp/` is the byte-identical Alkaid bare-metal BSP snapshot.
- `npu_sources.mk` references the repository's canonical `driver/` sources.
- `apps/tiny_aot/` reserves the first system test application location.

The upstream `bsp.mk` is retained as provenance and is not the final SOC build
entry. Its `BinToMem.py` variable is unused and points to a file absent from the
pinned upstream commit. The new SOC application makefile should call
`SOC/tools/split_memory.sh` explicitly and reserve a 256-byte-aligned DTCM DMA
arena in a derived linker script.
