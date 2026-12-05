# EP16 dedicated shared8 and next-prefix lookahead

Parent `31e875f5074f21a1c6fc0157eca0385bbb858555` is the separate full8+owner
candidate. This source adds one mechanism: a dedicated ninth BF16 input
allows next-token routes0..3 to load after the current k3 last reader.
No range830b or dP58caf change is included. This is conditional source
preparation; native/device/bitwise/performance/MFU results are NOT_RUN.

The existing two switches select this candidate by its exact source SHA:
`DEEPEP_MEGAMOE_W8A8_EP16_B7_UNPERMUTE=1` and
`DEEPEP_MEGAMOE_W8A8_EP16_B7_DW1_OWNER_ROTATE=1`. All strict parent B7 and
mask22 flags remain required. No switch, build recipe or host gate changes.
The current exact EP16/shared/MXFP8 forward guard is retained and lookahead
additionally requires32 Cube blocks. Non32 uses original full8. Unsupported
shape, EP8 and legacy two-input paths retain their existing fallbacks.

## Frozen model read before implementation

`harness/ep16-w8a8-mfu90/model/r07-lookahead-constraints/check-results.json`
reports PASS_BOUNDED_PROJECTION_ONLY under frozen CannBot
`fddbb2217ca086111889aa86d98a31b4115d9e60`. The positive contract hash is
`3420871153ad03ccdbe5c2eaaec1d8cfa1a8d00c3ce99ab73a38ce89bff6f7d8`.
The100-task three-token trace rejects premature EVENT0 return, shared/input0
alias, output-slot alias and missing final output drain. This receipt arrived
before any candidate source implementation.

Every parent full8 view stays fixed. Dedicated shared8 is appended at
[229376,243712), length14336. Total243712 B (238 KiB) is below the static
253952 B cap by10240 B (10 KiB). Actual platform/free UB and lowering remain
UNKNOWN/NOT_RUN; the device specialization retains its real Catlass UB check.

## Ownership and event sequence

The prologue loads tokenA groups0/1 using original banks0/1. After A:k3's
last V reader, return then consume V_MTE2_0, enqueue B:k0..3 into input0..3,
and publish no MTE2_V0 yet. Consume A group1 normally and round the routed
sum to BF16. After the original sharedReady wait, load A shared to dedicated
shared8. The unchanged MTE2_V0 Set/Wait pair now retires both B prefix and
A shared in their common MTE2 FIFO. B prefix is ready when this wait completes.

Keep EVENT0 held at A shared end. B skips its group0 load and repeated ready
wait; B loads group1 normally. Only after B:k3 retires can EVENT0 be returned
for C prefix. The preceding shared8 readers have retired before this later
k3 boundary, including the original blocking V_MTE3 output handoff. Final
token has no future prefix, consumes its k3 credit for shared DMA and returns
EVENT0 after final shared readers. The four original input/output drains and
PIPE_ALL remain byte-for-byte unchanged. Zero assigned tokens only drain the
four initial credits. No additional hardware event ID is used.

TopK order, each FP32 Cast/Add and V fence, routed BF16 rounding, shared L2
bypass, shared readiness/publication, shared FP32 add and second BF16 rounding,
V_MTE3 handoff and output store semantics remain the parent's operations.
Backward/owner scheduling and all other production files are unchanged.

## Checks and recovery

```text
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_lookahead.py ../../../model/r07-lookahead-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_full8.py ../../../model/r06-constraints
python experiments/megamoe/tests/w8a8/check_ep16_unpermute_primitives.py
python -m pytest -q tests/runtime/test_build.py tests/runtime/test_ep16_dw1_owner.py -k "w8a8_candidate or ep16 or weight_prefetch or full8" -rs
```

The lookahead checker binds declared intervals and explicit task/event endpoints
to the frozen positive contract. Its CPU replay checks zero/single/multitoken
counts0/1/2/3/5/65/127, nonzero starts31/255/256/4031/17, exactly-once route GM
mapping, carried-prefix ownership, physical event-token balance and a separate
FP64-pair-to-FP32 ordered TopK8 plus BF16/shared arithmetic oracle at H7168.
Shared-slot alias, premature EVENT0 return and missing-drain host mutations
must fail. This is a finite host reconstruction, not execution of device C++.
The compiled production-helper contract additionally asserts the inherited
full8 views and new243712-byte layout; a host compiler is required to run it.

Local results: lookahead100-task/24-event identity and all seven host replay
cases PASS; both inherited full8 model and BF16 arithmetic checks PASS;
targeted pytest183 PASS,54 SKIP,99 deselected. C++26/CMake28 are NOT_RUN
because local tools are absent. `git diff --check` PASS.

Current shared DMA follows the next prefix in MTE2 FIFO, so lookahead may
delay current shared/output. SharedReady can reduce opportunity. No speedup
is predicted. Global Combine freshness/readiness, producer caches and initial
event availability remain external preconditions. Full producer DAG, lowering,
physical event behavior, actual UB, sequence stress, all-rank bitwise and
performance require root's independent native/device review and execution.
No remote access, device job, harness change, CURRENT edit, PR or push was made.
