# LFM2 static decode bare-metal application

This app runs one compiler-composed LFM2 static decode command image from
external DDR.  The ELF contains only the driver, scalar descriptor and UART
loop.  It does not embed the command image, weights, native-Q6 embedding
image, KV initialization image, tokenizer image or scratch buffers.

The static decode target only links the command/device/memory/runtime portions
of the NPU driver.  It does not link `npu_tvm_runtime.c`, `npu_direct_panel.c`,
`npu_packed_int4.c` or the SoC CPU-copy DMA helper: its command image and
driver-only entry are generated specifically for this artifact, so generic
DLTensor binding, CPU panel packing and host copy code cannot become an
accidental part of the bare-metal model path.

At startup the generated descriptor programs the five NPU global DDR bases:
`input`, `weight`, `work`, `output`, and `kv`.  Each has a fixed 16 MiB static
AREF window, while its `artifact_bytes` records the complete mapped image.
This distinction matters for the native-Q6 embedding: `GATHER_ND` uses the
dynamic token index and can reach rows beyond the first 16 MiB, while static
AREF offsets retain `static_aref_base_ref=0`.  Thus the zero reference is not
silently rebased when the dynamic embedding lookup crosses the 16 MiB static
window.  The package's M_AXI aperture must cover all full images and command
programs.

The generated `l1_state_init_program` is mandatory when the artifact says
that ShortConv history must be zeroed.  It is launched once by the NPU before
the first token; the app never uses CPU `memset` for L1 state.  Package setup
maps prebuilt DDR files, or uses DMA outside this application if a platform
needs to stage storage.  It must not make the RV64 copy model tensors.

For each token, the CPU opens the gated L1 host window only while the NPU is
idle, writes one 64-bit word whose low 32 bits are the input token, starts and
waits for the command sequencer, then reads one 64-bit word whose low 32 bits
are the NPU Argmax token.  The generated streaming helper immediately sends
that token's UTF-8 bytes to UART before the next call.  There is no CPU logits
readback, tensor copy, vector arithmetic or floating-point arithmetic.

By default the current compiler artifact is explicitly a **single fixed
position**.  Its package layout must set `maximum_new_tokens` to `1`; this app
rejects a larger value and preserves the existing one-position T17 smoke
entry.  It is a deployment and SoC integration step, not a complete chat
loop: long-context decode requires dynamic valid-token/mask semantics or a
separately exported bounded position package before it can be enabled.

## Optional bounded position stream

`compiler/tvm_backend/lfm2_static_position_package.py` can package a complete
contiguous prefix of independently exported fixed-position cmd128 images.  The
bare-metal app enables its selector only when **both** of these explicit inputs
are passed to `make`:

- `LFM2_STATIC_POSITION_PACKAGE`: the package manifest from that packager;
- `LFM2_STATIC_POSITION_DISPATCH_DIR`: the directory containing the generated
  `lfm2_350m_static_position_dispatch.h/.c` for that same manifest.

The build runs `soc/tools/lfm2_static_position_app_contract.py` before linking.
It rejects a profile-only JSON, a missing/changed command bank or selector,
noncontiguous variants, incompatible shared DDR layout, mismatched L1 scalar
addresses, a nonzero first position, or a selector whose M_AXI
extension/program table does not match the manifest.  The command-bank file
is checked against its declared byte count and SHA-256 before the app is
linked.  Position zero is required because the normal runner performs the
NPU-only zero-once ShortConv L1 initialization; starting at a later position
would require a separately validated restore image for all persistent state.

The generated base layout intentionally remains `maximum_new_tokens=1` so the
fixed-position runner contract remains valid.  In optional mode the app first
calls `lfm2_350m_static_position_extend_config()` to expand M_AXI **before**
`lfm2_350m_decode_soc_init()`.  The runner then configures GADDR and executes
the state initializer once.  The streaming callback begins at position zero,
selects exactly one cmd128 program per token, and increments the position only
after a successful result.  It performs the same 4-byte input hand-off and
4-byte Argmax readback as the default path; it never uses CPU tensor copies,
packing, vector math, or floating point.

For example, after all required position images have been exported and packed
as one bounded prefix:

```sh
make -C soc/sw/apps/lfm2_decode \
  BUILD_DIR="$PWD/.work/lfm2_positions/app_build" \
  GENERATED_DIR="$PWD/.work/lfm2_positions/runner_generated" \
  LFM2_DECODE_ARTIFACT="$PWD/.work/lfm2_positions/position-0.plan.json" \
  LFM2_DDR_LAYOUT="$PWD/.work/lfm2_positions/shared.soc_ddr_layout.json" \
  LFM2_STREAMING_DIR="$PWD/.work/lfm2_positions" \
  LFM2_STATIC_POSITION_PACKAGE="$PWD/.work/lfm2_positions/positions-0-N.json" \
  LFM2_STATIC_POSITION_DISPATCH_DIR="$PWD/.work/lfm2_positions/selector"
```

Boot/DPI setup must map the shared immutable payload **and** the command bank
at the physical addresses in `positions-0-N.json`; the selector's extended
M_AXI limit includes that bank.  The existing T=17 six-segment/one-file DDR
image and the current `0..31` command-size profile do not contain a complete
set of exported per-position command images, so they deliberately cannot
enable this mode yet.  The position=16 sanity package also begins at 16 and is
rejected by this app.  Thus this interface is ready for a real complete bounded
package but does not claim a verified multi-token LFM conversation today.

Generate the one-time NPU-only ShortConv state initializer next to an existing
position-specific export.  This is a compiler-host operation; the resulting
160-byte image is later mapped into DDR and launched by the NPU.  It does not
put model bytes in the ELF.

```sh
PYTHONPATH=compiler/tvm_backend:compiler/traditional python3 - <<'PY'
import json
from pathlib import Path
import lfm2_static_frontend

root = Path(".work/lfm2_static_decode_t17_20260909")
plan = json.loads((root / "lfm2.decode_t17.plan.json").read_text())
manifest = json.loads((root / "lfm2.decode_t17.manifest.json").read_text())
artifact = lfm2_static_frontend.write_static_decode_state_init_image(
    plan, root / "lfm2.decode_t17.state_init.cmd128.bin",
    dispatch_manifest=manifest,
)
(root / "lfm2.decode_t17.state_init.artifact.json").write_text(
    json.dumps(artifact, indent=2, sort_keys=True) + "\n"
)
PY
```

Then derive a direct DDR layout from the real artifact sizes, generate the
source descriptor, and compile the bare-metal image:

```sh
python3 compiler/tvm_backend/lfm2_soc_decode_runner.py \
  --artifact "$PWD/.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.plan.json" \
  --state-init-artifact "$PWD/.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.state_init.artifact.json" \
  --emit-reference-layout "$PWD/.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.soc_ddr_layout.json" \
  --streaming-header "$PWD/.work/lfm2_static_decode_t17_20260909/lfm2_350m_decode_token_stream.h" \
  --streaming-source "$PWD/.work/lfm2_static_decode_t17_20260909/lfm2_350m_decode_token_stream.c" \
  --output-dir "$PWD/.work/lfm2_static_decode_t17_20260909/soc_generated"

make -C soc/sw/apps/lfm2_decode \
  BUILD_DIR="$PWD/.work/lfm2_static_decode_t17_20260909/soc_app_build" \
  GENERATED_DIR="$PWD/.work/lfm2_static_decode_t17_20260909/soc_generated" \
  LFM2_DECODE_ARTIFACT="$PWD/.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.plan.json" \
  LFM2_DDR_LAYOUT="$PWD/.work/lfm2_static_decode_t17_20260909/lfm2.decode_t17.soc_ddr_layout.json" \
  LFM2_STREAMING_DIR="$PWD/.work/lfm2_static_decode_t17_20260909"
```

For the real T=17 export this yields 1,467,360 command bytes, a 134,217,728
byte native-Q6 embedding image, 265,502,720 weight bytes, 245,760 KV/RoPE
bytes, a 1,445,911 byte tokenizer and a 10-command/160-byte state-init image.
The emitted JSON records every physical address, the actual artifact byte
count and its 16 MiB static AREF window, so a DPI mapper or boot loader can
place each file without hand-maintained constants.

The initial token must be selected by the compiler for the position-specific
artifact.  For a position greater than zero, the package must also map an
already-prefilled compatible KV state; the zeroed `kv_rope` artifact alone is
only a structural single-token smoke setup.  The initialization program is
compiler-generated DMA/FILL, and is intentionally never replaced by a guessed
CPU loop.
