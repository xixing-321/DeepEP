# EP16 full8 forward + DW1 owner candidate

This is a conditional local source candidate, prepared from owner commit
`de41cd217a389478f7e526a4b4f3d0505ea20d1c` on the original
`905340498d5490fdd31d72a08f1c61b4ec4a0a61` basis via
`2ec0b7733be8ff8f38f7ce327a88c0c3c504a2f5`. It does not include the
unmeasured `830bfb0` DW1 range proposal or the `58caf` dP change.
The root executor decides whether the component evidence warrants a native
combination build and device validation. No remote access or device run was
performed during this source preparation.

## Source identity and scope

The following production files are byte-for-byte Git blob matches to full8
commit `dbd5eed685471231c8590b89b17345cedf01363c`:

- `csrc/kernels/mega_moe/common/mega_moe_w8a8_unpermute_layout.hpp`
- `csrc/kernels/mega_moe/stage/mega_moe_w8a8_unpermute_forward.hpp`
- `csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp`

The owner helper, backward entry and backward schedule remain byte-for-byte
matches to `de41`. All remaining production changes are switch declaration,
validation, CMake definition/export, baseline switch clearing and the host
policy's mask22 restriction when either component is selected. There is no
new arithmetic, reduction order, shared path, readiness operation or final
drain change relative to those two component implementations.

## Build contract

All values below have the `DEEPEP_MEGAMOE_W8A8_` prefix:

```text
EP16_B7=1
EP16_B7_TRANSPORT_MASK=22
EP16_B7_UNPERMUTE=1
EP16_B7_DW1_OWNER_ROTATE=1
INDEPENDENT_SCALE=1
DATA_STAGES=3
SCALE_K_BLOCKS=16
WEIGHT_PREFETCH=1
PIPELINED_UNPERMUTE=0
WEIGHT_ORDER=0
FORWARD_ORDER=0
PERSISTENT_WGRAD=0
```

Each component remains default-off and can still be selected independently.
Either selected component requires exact B7 with mask22; both enabled are
accepted only under that same contract. Unmodified B7 without either
component retains its explicit 0..31 transport-mask policy. Mixed experimental
recipes are rejected by Python and CMake before native compilation.

The host gate remains world16, M4096, H7168, F2560, TopK8, E8, clamp10,
shared/saved MXFP8, replay X, BF16 TopK and non-BF16 dispatch. The existing
forward device guard additionally checks the shared outputs/readiness and
saved-route state; owner rotation additionally requires 32 Cube blocks.
Unsupported shapes continue to use the baseline image; the original EP8 gate,
legacy two-input Unpermute branch and EP8 opt-in are retained. Both component
macros are explicitly zero in baseline device flags. Build fingerprints carry
both switches, so base, owner, full8 and combination have distinct cache keys.

## Resource and synchronization limits

The copied full8 layout uses eight independent BF16 inputs, two four-route
MTE2 event groups (IDs0/1), FP32 temp, two FP32 sums and two BF16 outputs:
229376 B (224 KiB). The modeled static Catlass cap is 253952 B, leaving
24576 B (24 KiB); actual platform/free UB is UNKNOWN. Cast/ordered TopK
accumulation and routed FP32->BF16 then shared BF16->FP32/add->BF16 boundaries
are the full8 component's unchanged implementation.

The frozen r06 contract/hash is
`77906b5db125860fe021156f37818560c9f77bb5bca170c29042b3d8d57548a7`.
Its checked three-token projection covers group credits, input0 shared reuse,
output ping-pong wrap and exit drains. Global Combine/shared readiness are
external preconditions; full producer DAG, lowering and actual event behavior
are outside this projection. Combining independent forward and backward
components does not establish their joint compiled resource or device result.

## Host validation and recovery

```text
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py -k "w8a8_candidate or ep16 or weight_prefetch or full8" -rs
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_full8.py ../../../model/r06-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_primitives.py
```

Local result: 183 PASS, 54 SKIP, 99 deselected. Skips are 26 production-helper
C++ variants and 28 actual CMake policy/baseline-isolation cases because the
local tools are unavailable. Those cases are NOT_RUN and must run in the
parent build environment. Python checks exhaust every transport mask for all
four component switch states, reject mixed B7 recipes, and distinguish cache
identities. Production-helper tests cover the combination, exact owner job
coverage/borrow-prefix/drain-suffix mapping, full8/legacy layout constants,
all host shape exclusions and the original EP8 gate.

The layout/model check passes 100 tasks/28 event generations across three
tokens; the arithmetic check passes all 65280 finite BF16 widen/round-trip
encodings and 128x7168 ordered TopK8 cases including rounding/order witnesses.
They do not execute the accelerator kernel. `git diff --check` passes.

Combination native build, physical resources/events, all-rank bitwise,
sequence stress, timing/MFU, whole-model correctness and training quality are
NOT_RUN. No device or 90% PASS is asserted. Recovery is the exact candidate
branch/worktree and the commands above; runner adaptation, exact native
identity and device submission remain with the root executor.
