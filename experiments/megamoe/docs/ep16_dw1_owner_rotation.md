# EP16 B7 mask22 routed dW1 owner rotation

This candidate changes one mechanism: the starting output-job residue assigned
to each Cube for each routed expert. The measured `de41cd2` artifact was based
on device source `2ec0b7733be8ff8f38f7ce327a88c0c3c504a2f5`. It does not change output tile
coordinates, swizzle, M/N/K tiles, K reduction order, borrowing policy, dW2,
shared experts, or the MMAD implementation.

Enable with `DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE=1`, alongside exact
B7: `EP16_B7=1`, `EP16_B7_TRANSPORT_MASK=22`, `INDEPENDENT_SCALE=1`,
`DATA_STAGES=3`, `SCALE_K_BLOCKS=16`, `WEIGHT_PREFETCH=1`. All names use the
`DEEPEP_MEGAMOE_W8A8_` prefix. `PIPELINED_UNPERMUTE`, `WEIGHT_ORDER`,
`FORWARD_ORDER` and `PERSISTENT_WGRAD` stay zero. The new switch defaults to
zero, participates in native build metadata/cache identity, and is explicitly
zero in baseline device flags. Python and CMake reject partial/mixed policies
or a transport other than mask22. Host dispatch retains the original B7 shape,
saved/replay/shared and numerical-contract checks. Device rotation additionally
requires EP16 M4096/H7168/F2560/K8/E8 and exactly 32 Cube blocks. Other runtime
shapes/core counts retain their original first-job ownership.

The exact dW1 output is 5120 by 7168, divided into 560 full 256 by 256 tiles.
Baseline expert e assigns jobs b, b+32, ... to Cube b, repeating the same
17-versus-18-tile remainder at every expert. Define
`rotation = (e * (560 % 32)) % 32` and
`first = (b + 32 - rotation) % 32`; subsequent jobs remain `first + j*32`.
Even experts retain the original residue, and odd experts swap the two halves
of Cube owners. Eight nonempty experts therefore have 140 tiles per Cube,
versus the original 136 or 144. Source-matched R04 capture receipts report
4096 canonical rows for every expert, so K4096 and full output tiles make this
an exact arithmetic-work count for that invocation. It is not a service-time
model or a performance forecast. Unequal K/empty experts preserve exact work,
but fixed rotation need not improve every distribution.

## Ownership and lifecycle proof

For each expert, b -> (b - rotation) mod 32 is a permutation of residues.
Residue classes partition `[0,560)`, so each output tile has exactly one owner.
All three cursor starts use the same `FirstDw1Job`: backward entry, expert
advance during opportunistic borrowing, and expert advance in the final drain.
Borrowing increments the existing cursor by 32; the drain resumes that cursor
without restarting it. There is no second iterator, ready-expert scan, expert
reordering, or additional output write. Empty experts retain their canonical
expert index when advancing. `MakeDw1Params` and `PadBegin` are unchanged, so
canonical rows, padded K rows, expert output offsets and transpose behavior
stay attached to the same expert and tile.

Borrowed reads still check the actual job's DZ stripe or every DZ_DONE
producer, and every WGRAD_READY producer. Final drain still follows all dX/DZ
dependencies and waits for all expert WGRAD_READY producers. It uses the same
FP8 data/scales and existing L2 policies; no buffer freshness assumption is
removed. FIX_S event 7 retirement and one DW_DONE publication per physical
Cube remain unchanged. Every AIV waits for the same 32 publications. Changing
tile ownership does not change any ready-counter threshold or producer count.

The existing `FullKGemm` already preserves L1/L0/MMAD ring progression across
individual tile calls. The candidate keeps that object, TPipe, tile calls and
event sequence. It allocates no L1/L0/UB/GM bytes, event IDs, counters, queues,
or shared state. Only the scalar first-job calculation changes. Existing
resources are physical shared storage; this change introduces no overlapping
resource wrapper or second execution engine. Native lowering/resource use
still requires target compiler verification.

## Validation scope

`tests/runtime/test_build.py` covers invalid values, strict Python policy
rejection and cache-key isolation. `tests/runtime/test_ep16_dw1_owner.py`
compiles the production helper and host gate without an SDK, and executes
the actual CMake policy block independently of SDK discovery. The C++ contract
checks default-off/strict gates, all remainders across several core counts,
eight experts, borrowed-prefix/drained-suffix coverage, no duplicates,
output-tail/empty-expert work conservation, padded K and the frozen
136/144 -> 140 load counts. It intentionally skips when C++ or CMake is absent;
a skip is NOT_RUN.

Source audit and offline arithmetic mapping are not device correctness.
The original `de41cd217a389478f7e526a4b4f3d0505ea20d1c` artifact compiled
successfully and completed `ep16-b7-dw1-owner-r02`: 128/128 balanced output
hashes, raw tuned images and per-call durations checked on all 16 ranks,
both nodes exit 0, ownership checks passed and no ERROR/FATAL in run-scoped
logs. This is limited balanced screening, not full precision acceptance.

| Original mask22 artifact | Forward P50 / MFU | Backward P50 / MFU |
| --- | ---: | ---: |
| Matched B7 control `2ec0b773` | 5.391876625 ms / 87.1240350% | 10.6315884375 ms / 88.3709995% |
| Owner rotation `de41cd2` | 5.3857775 ms / 87.2226987% | 10.55598625 ms / 89.0039143% |

These complete fused kernels include eight routed and one shared expert,
Timer OFF, warmup 2 and 12 measured calls. Each sample takes max16 before P50;
the denominator is 864 TFLOP/s per rank. Backward was 75.6021875 us shorter
than this control; the small forward difference does not establish a stable
gain. The remaining gaps to 90% were 166.199189 us forward and 116.829628 us
backward. [The compact receipt](w8a8-ep16-dw1-owner-screening.json) preserves
samples, statistics, exact source identities and raw-archive hashes.

This PR also includes upstream `58caf406` dP batching, which was absent from
the measured owner artifact. Native/device validation and timing of the
combined PR artifact are **NOT_RUN**. Full routing/boundary regressions,
reverse-microbatch and slot-wrap stress, diagnostic finish-spread change,
two formal ABBA rounds, full-model correctness/performance and training
quality are **NOT_RUN**. No 90% attainment is claimed.
