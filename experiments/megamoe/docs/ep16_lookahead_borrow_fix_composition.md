# R09 lookahead + refined borrow-FIX composition

Parent/source FWD: `402393edd6f96e72f6430e0c2c262bc5d7d60cb3`.
BWD source component: `7ce4267b828f118e5f93c99610dec40d1814b8f8`.
This is one R09 combination preparation, with no new optimization mechanism,
variant, host gate, build flag, public API, numerical operation or resource
reservation. Unrefined83f is historical and not a selected component; range830b
and dP58caf are excluded. No intermediate83f tree is published or made eligible.

Before importing the BWD component, the frozen CannBot checker
`fddbb2217ca086111889aa86d98a31b4115d9e60` and all four dependency hashes were
verified, then existing JSON fixtures were checked in memory without rewriting
any harness/model artifact. R07 lookahead:1 positive PASS,4 negatives rejected;
refined R08:6 positives PASS,6 negatives rejected. The full handoff-pair omission
control still passes its bounded projection and remains NOT_PROVEN_UNSAFE.
Receipt SHA256 values are respectively
`ad9a441eaad60f1efcd8c91f1266d1756e8ded350ebf1cc63ec2f6709257606c` and
`bdc60f6138db7ef02f24c6ab8d33e89f42caee2ebd175c85038ba988e6c868f6`.

Composition relies on the existing separate FWD and BWD kernel invocations and
unchanged caller ordering. Forward's dedicated shared8, EVENT0 prefix carry,
shared readiness/rounding and exit drains remain exactly402. Backward's
same-expert/fixed-K borrowing, pending-expert boundary FIX closure, helper-exit
closure and terminal drains remain exactly7ce. Each kernel retains its own
resource/object lifetime; no activation ownership, readiness flag, saved state,
stream/event handoff or shared buffer lifetime is changed to compose them.
The per-branch finite contracts are reapplied; no full global execution model,
new cross-kernel overlap proof or optimality result is claimed.

Forward UB remains243712 B with10240 B static headroom; actual free UB and
lowering remain UNKNOWN/NOT_RUN. Backward adds no UB/L1/L0 allocation. The
inherited UNIT_FLAG/scale protocol and unresolved lowered internal MTE1_M event
ID retain their existing evidentiary limits. Timer per-tile BWD intervals on
eligible deferred paths retain the documented issue/completion attribution
caveat. Source identity alone does not establish combination native resources,
all-rank bitwise, clean device exits, latency or MFU.

Use the same `DEEPEP_MEGAMOE_W8A8_` flags as the parent:
EP16_B7=1, EP16_B7_TRANSPORT_MASK=22, EP16_B7_UNPERMUTE=1,
EP16_B7_DW1_OWNER_ROTATE=1, INDEPENDENT_SCALE=1, DATA_STAGES=3,
SCALE_K_BLOCKS=16, WEIGHT_PREFETCH=1, PIPELINED_UNPERMUTE=0,
WEIGHT_ORDER=0, FORWARD_ORDER=0, PERSISTENT_WGRAD=0. Exact SHA distinguishes
this combination. Existing exact shape/shared/save gates and32-Cube lookahead
guard, non32 full8 fallback and EP8/unsupported fallbacks remain unchanged.

The component timings motivate testing only: their savings are not added.
Combination native, device, bitwise, performance/MFU, full-model correctness
and training quality are NOT_RUN. Root decides whether to compile after its
current trace/measurement work. This preparation performs no native build,
remote/device action, harness/CURRENT change, PR or push.

## Source identity and host summary

`ep16_lookahead_borrow_fix_source_identity.json` pins Git blobs and SHA256 for
three FWD production files exactly402 and three BWD/helper files exactly7ce.
No production adaptation was needed; the original build/host gates and public
entrypoints remain the402 parent's blobs. The companion identity test also
pins the two reapplied model receipt hashes.

Host command from this source root:

```text
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py tests/runtime/test_ep16_dw1_borrow_fix.py tests/runtime/test_ep16_lookahead_borrow_composition.py -k "w8a8_candidate or ep16 or weight_prefetch or borrow or r08 or expert_boundary or declared_contract" -rs
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_lookahead.py ../../../model/r07-lookahead-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_full8.py ../../../model/r06-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_primitives.py
```

Result186 PASS,60 SKIP,99 deselected; all three Python lookahead/full8/rounding
checks PASS and `git diff --check` PASS. The60 skips are26 production-owner C++
variants,28 actual CMake policy/isolation cases and6 borrow-method C++ cases.
C++/CMake are unavailable locally, so those executions remain NOT_RUN. The
borrow mock now defaults to the actual dual-flag recipe with UNPERMUTE=1;
a separate UNPERMUTE=0 control retains component coverage. Its complete
expert-boundary deletion mutation also compiles under UNPERMUTE=1. All existing
shape/mask/owner-off and per-expert lifetime controls remain. These cases
execute extracted actual methods with framework mocks when a compiler is
available; they do not establish CANN or device behavior.
