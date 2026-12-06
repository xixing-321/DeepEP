# PR #24 使用说明：EP64 Dispatch 双轮转

核对日期：2026-12-06。本文是操作说明，编写本文没有启动设备实验。

- PR：https://github.com/xixing-321/DeepEP/pull/24
- 分支：`meng-jia/DeepEP:perf/ep64-dispatch-pair`
- 本文固定的设备 kernel 实现提交：`bf9e3d454679897a6c6fdb1ef7b799ea4b38d983`；运行使用含加载检查及运行时 launch-barrier 的 PR head，并单独冻结实际 checkout SHA。设备 kernel 目录保持不变；Host 发射、绑定及相应构建配置的窄范围变更需单独审查并归档，不能冒充原 native 产物。
- 修改前基线：`7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1`
- 本聊天已有验证：原机制的 13 项主机测试通过；本次加载修正新增 20 项无 SDK/device 的 mock 回归测试通过。本次修正的 Ascend 原生加载、设备逐 bit、性能、整模型及训练质量均为 **NOT_RUN**。用户另提供了原 PR24 的设备实验摘要，其完整原始收据尚待本聊天独立核验；不能把历史 MFU 当成本次修正的成绩。

当前下一轮固定原算法、比较物理路径的任务见[执行与核验入口](ep64_validation_next_round.md)。该任务使用 pair0；下文 pair0/pair1 对照流程用于原 PR24 候选的独立验证，不自动恢复候选队列。

## 1. 开关是什么，改变了什么

**本说明完全沿用“同组 Combine 插入推迟 Dispatch，固定 wave 和 peer 分工，只调整轮转”的单机制实验思路。** 对应关系如下：

| 实验约束 | 本文对应部分 |
|---|---|
| 固定 wave、peer/owner 分工和发送配额，只调整轮转位置 | 第 1 节的顺序变化；第 2 节的固定配置 |
| 同一源码仅比较轮转开关 0/1 | 第 4 节分别构建 pair0 / pair1；第 5 节核对产物 |
| 保持数值结果，验证真实调度变化 | 第 6 节逐 bit；第 8、9 节核对 trace 与门控 |
| 验证 Dispatch 提前是否真正缩短完整前向 | 第 7、9 节重复对照，并检查 Combine 尾部和反向 |

这里不包含 peer 提交错峰、owner 重分配、wave 大小调整或 Combine 配额 2→1。第 6–8 节是后续设备实验的操作说明；新增运行时 launch-barrier 用于独立诊断，**本次源码修订不启动设备**。

```bash
export DEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR=1
```

这是**构建期开关**，默认 `0`，只接受 `0/1`。设置后必须构建并安装对应 wheel；对已安装的旧 wheel，仅在运行时设置变量没有作用。

它调整前向 Dispatch 和非阻塞 Combine 的轮转位置，保持 Dispatch 每次最多 16 行、Combine 每次最多 2 个 M256 行组：

```text
原顺序：D16 → C2 → D16 → C2 → D16 → C2 → D8 → C2
新顺序：D16 → D16 → C2 → C2 → D16 → D8 → C2 → C2
```

`C2` 表示最多发送两组；没有待发送数据或数据未就绪时不保证发生发送。保持的是服务机会规则与上限，不保证实际发送次数相同。最终阻塞排空、同步、peer/owner 分工、目标地址、数值顺序及反向算法保持原实现。

**不要同时改变 peer 顺序、owner 或通信 mask 来评价这一个机制。** 新排布可能提前供给 GMM1，也可能延长 Combine 尾部，需要完整 kernel 对照判断。

## 2. 适用配置与生效条件

| 项目 | 本候选要求 |
|---|---|
| 规模 | 8 节点 × 8 卡，EP64 |
| 每卡输入 | M4096、H7168、F2560、TopK8 |
| 专家 | 每卡 8 路由专家＋融合共享 MXFP8 专家 |
| 路径 | MXFP8 输入、TopK 权重预取、非量化 Combine、保存 routes 的训练路径 |
| 通信 | mask12：前向 Dispatch MTE、前向 Combine MTE、反向重传 X UDMA、反向 Dispatch dY UDMA、反向 Combine dX MTE |
| 内部 tiling | `scratchWaveSlots=0`、7 个 M256 行组/wave、32 个 owner、`maxOutputSize=32768` |

EP8、EP16、EP32 或不满足门控的调用沿用原顺序。EP64 不依赖旧 EP8 的 `_tuned` 入口；不要用是否出现 `_tuned` 来判断本候选生效。

`_C.w8a8_dispatch_pair == True` 只证明加载库包含开关；还要核对实际 tiling 和 trace 的调用顺序。

## 3. 环境与源码准备

以下命令在 **Linux Ascend 构建/运行环境**执行，不是 Windows PowerShell。复用基线已验证的 CANN 9.2.0、Python 3.11 或以上、匹配的 torch/torch-npu、SHMEM 和 Catlass；不要为本次对照升级运行栈。构建入口使用仓库锁定依赖。当前精度参考的 routed clipped SwiGLU 还依赖 `cann_ops_nn.clipped_swiglu`，`fsdpturbo-clipped` 共享激活依赖 `fsdp_turbo.ops.clipped_swiglu`；仅能导入 torch/torch_npu 不代表依赖齐备，应复用基线对应包及其 native 依赖。

八节点必须能访问同一个共享目录，源代码路径也需一致；先核对整组资源、通信网络和环境一致性。本文不提供停止其他作业的命令。

在共享目录准备一次源码；示例目录首次使用时必须不存在：

```bash
set -euo pipefail
export PR24_ROOT="/mnt/share/$USER/pr24-bf9e3d4"
export DEEPEP_REPO="$PR24_ROOT/source"
export PR24_IMPL_SHA=bf9e3d454679897a6c6fdb1ef7b799ea4b38d983
mkdir -p "$PR24_ROOT"
git clone --no-checkout https://github.com/xixing-321/DeepEP.git "$DEEPEP_REPO"
git -C "$DEEPEP_REPO" fetch origin refs/pull/24/head
export PR24_SHA=$(git -C "$DEEPEP_REPO" rev-parse FETCH_HEAD)
git -C "$DEEPEP_REPO" merge-base --is-ancestor "$PR24_IMPL_SHA" "$PR24_SHA"
git -C "$DEEPEP_REPO" diff --exit-code "$PR24_IMPL_SHA" "$PR24_SHA" -- \
    experiments/megamoe/csrc experiments/megamoe/scripts/build.sh \
    ':(exclude)experiments/megamoe/csrc/bench_launch_barrier.hpp' \
    ':(exclude)experiments/megamoe/csrc/bindings.cpp' \
    ':(exclude)experiments/megamoe/csrc/forward.cpp' \
    ':(exclude)experiments/megamoe/csrc/backward.cpp'
git -C "$DEEPEP_REPO" diff "$PR24_IMPL_SHA" "$PR24_SHA" -- \
    experiments/megamoe/csrc/bench_launch_barrier.hpp \
    experiments/megamoe/csrc/bindings.cpp experiments/megamoe/csrc/forward.cpp \
    experiments/megamoe/csrc/backward.cpp experiments/megamoe/CMakeLists.txt \
    build_support.py experiments/megamoe/python/deep_ep_experimental/megamoe/api.py \
    > "$PR24_ROOT/host-launch-review.patch"
git -C "$DEEPEP_REPO" checkout --detach "$PR24_SHA"
git -C "$DEEPEP_REPO" diff --quiet HEAD
printf 'kernel_impl=%s\ncheckout=%s\n' "$PR24_IMPL_SHA" "$PR24_SHA" > "$PR24_ROOT/source-identity.txt"
sha256sum "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" >> "$PR24_ROOT/source-identity.txt"
```

如果已有核验过的干净源码，直接设置上述变量并核验 SHA，不重复 clone。PR head 可能继续前进：只在准备时解析一次，将实际 `PR24_SHA` 及 launcher 哈希记入收据，八节点随后使用同一冻结 SHA。上述检查要求设备 kernel 目录及其余 Host 实现未变；列出的四个 Host 文件、CMake/build-support 和 Python API 的既有配置一致性检查可因运行时 barrier 变更而不同，必须审查 `host-launch-review.patch`，确认只涉及默认关闭的入核 barrier 控制、绑定、状态一致性预检及旧构建选项移除。任一其他算法变更或上述检查失败都需另行冻结实现与匹配基线。不要退回固定实现提交的旧 launcher/native，否则会缺少本次身份检查和运行时接口。

加载已有环境，例如以下路径仅在实际存在、与基线一致时使用。先核对 `set_env.sh` 的硬编码绝对路径；迁移的 CANN 可能仍引用旧目录。仅在确认旧路径与本次 SDK 是同一版本/同一产物后，在任务目录生成环境脚本副本修正路径并记录哈希，再加载该副本；不要修改共享 SDK 或升级 CANN 来绕过加载失败。加载后核对 `ASCEND_HOME_PATH`、`ASCEND_OPP_PATH`、`PATH`、`LD_LIBRARY_PATH` 的实际解析路径，不能只凭 `source` 退出码判定成功。

```bash
source /mnt/share/cann/9.2.0/cann-9.2.0/set_env.sh
export PYTHON=/mnt/share/envs/dxz_llm/bin/python
"$PYTHON" - <<'PY'
import hashlib, pathlib, sys
import torch, torch_npu, cann_ops_nn, fsdp_turbo
from cann_ops_nn import clipped_swiglu as routed_clipped_swiglu
from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu as shared_clipped_swiglu
assert callable(routed_clipped_swiglu) and callable(shared_clipped_swiglu)
print(sys.version, torch.__version__, torch_npu.__version__)
for module in (torch, torch_npu, cann_ops_nn, fsdp_turbo):
    path = pathlib.Path(module.__file__).resolve()
    print(module.__name__, path, hashlib.sha256(path.read_bytes()).hexdigest())
PY
```

每台运行节点都需要设置同样的 `PR24_ROOT`、`DEEPEP_REPO`、`PR24_IMPL_SHA`、`PR24_SHA`、`PYTHON`，并加载同一 CANN 环境。包入口哈希是身份线索，仍需保留基线依赖版本与 native 产物收据。

## 4. 分别构建关闭版和开启版

在一个构建节点串行执行。每个版本会生成 perf（Timer OFF）和 timer（Timer ON、detail OFF）两个 wheel：

```bash
for pair in 0 1; do
    export DEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR="$pair"
    export P1_SHARED_DIR="$PR24_ROOT/pair$pair"
    bash "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" build
    (cd "$P1_SHARED_DIR/wheels/$PR24_SHA" && sha256sum -c SHA256SUMS)
done
```

**必须使用不同的 `P1_SHARED_DIR`。** 现有脚本按源码 SHA 发布 wheel，同一提交的开关 0/1 若共用目录，会发生产物冲突；已发布目录会被脚本拒绝覆盖。不要删除旧收据来重建，确需重建时换任务目录。

脚本保留外部设置的 `DISPATCH_PAIR`，但固定关闭其他历史 W8A8 调优项，适合单机制对照。它显式设置 `TIMER_DETAIL=OFF`；在外部设置 detail ON 不会改变该脚本的构建结果。

## 5. 安装并核对产物身份（每台节点执行）

先选择 `PAIR=0` 完成对照，再选择 `PAIR=1` 完成候选。不要在两个版本同时跑设备任务。以下独立环境用于精度检查和后续离线导出；正式跑分脚本还会自行创建临时环境。

```bash
export PAIR=0  # 候选改为 1
export P1_SHARED_DIR="$PR24_ROOT/pair$PAIR"
export CHECK_ROOT="${TMPDIR:-/tmp}/pr24-$USER-$PR24_SHA-pair$PAIR"
mkdir -p "$CHECK_ROOT"
wheel_root="$P1_SHARED_DIR/wheels/$PR24_SHA"
(cd "$wheel_root" && sha256sum -c SHA256SUMS)
for mode in perf timer; do
    envdir="$CHECK_ROOT/$mode"
    "$PYTHON" -m venv --system-site-packages "$envdir"
    # 基础 Python 自身可能来自 venv，显式继承其 site-packages。
    "$PYTHON" -c 'import site; print("\n".join(site.getsitepackages()))' |
        "$envdir/bin/python" -c 'import pathlib,sys,sysconfig; (pathlib.Path(sysconfig.get_path("purelib"))/"p1_parent_env.pth").write_text(sys.stdin.read())'
    "$envdir/bin/python" -m pip install --no-deps --force-reinstall \
        "$wheel_root/$mode/$(cat "$wheel_root/$mode/wheel.txt")"
    (cd "$CHECK_ROOT"; env -u PYTHONPATH PYTHONNOUSERSITE=1 \
        "$envdir/bin/python" - "$PAIR" "$mode" <<'PY'
import hashlib, json, pathlib, sys
import torch, torch_npu
import deep_ep
from deep_ep._native import require_native
core = require_native('PR24 identity probe')
from deep_ep_experimental.megamoe import _C
identity = {}
for name, module in (('deep_ep', deep_ep), ('core', core), ('megamoe', _C)):
    path = pathlib.Path(module.__file__).resolve()
    if not path.is_relative_to(pathlib.Path(sys.prefix).resolve()):
        raise RuntimeError(f'Wrong installed {name}: {path}; prefix={sys.prefix}')
    identity[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
kernel = pathlib.Path(_C.__file__).resolve().with_name('libmegamoe_kernel.so').resolve()
mapped = set()
for line in pathlib.Path('/proc/self/maps').read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and pathlib.Path(fields[5].removesuffix(' (deleted)')).name == kernel.name:
        if fields[5].endswith(' (deleted)'):
            raise RuntimeError('Loaded MegaMoE kernel has been deleted')
        mapped.add(pathlib.Path(fields[5]).resolve())
if mapped != {kernel} or not kernel.is_relative_to(pathlib.Path(sys.prefix).resolve()):
    raise RuntimeError(f'Wrong loaded MegaMoE kernel: {mapped}; expected {kernel}')
identity['megamoe_kernel'] = dict(path=str(kernel), sha256=hashlib.sha256(kernel.read_bytes()).hexdigest())
if sys.argv[1] not in ('0', '1') or bool(_C.w8a8_dispatch_pair) != bool(int(sys.argv[1])):
    raise RuntimeError('Wrong dispatch_pair')
if sys.argv[2] not in ('perf', 'timer') or bool(_C.timer_enabled) != (sys.argv[2] == 'timer'):
    raise RuntimeError('Wrong Timer setting')
identity.update(pair=bool(_C.w8a8_dispatch_pair), timer=bool(_C.timer_enabled),
                launch_barrier=bool(_C._get_bench_launch_barrier()),
                torch=torch.__version__, torch_npu=torch_npu.__version__)
print('P1_NATIVE_IDENTITY ' + json.dumps(identity, sort_keys=True))
PY
    ) | tee "$CHECK_ROOT/$mode-identity.txt"
done
```

必须先调用 `require_native`，由 core 校验并预载 wheel 内的 SHMEM，再导入 MegaMoE `_C`。还需核对 `/proc/self/maps` 中实际加载的 `libmegamoe_kernel.so` 是同一 wheel 内的设备库并记录哈希，仅记录 pybind `_C` 不足以确认设备代码身份。把八节点身份输出复制到本次运行证据目录。脚本的默认通信 mask 不替代本实验显式指定的 mask12。

## 6. 先做开关 0/1 的 64-rank 逐 bit 对照

现有 `run_p1_ep64.sh run` 带 `--skip precision`，其 `passed=true` **不能证明八类输出逐 bit 已检查**。先独立运行以下精度入口，两个版本使用相同输入和 seed。

在共享目录创建一次 worker（不修改源码）：

```bash
mkdir -p "$PR24_ROOT/tools"
cat > "$PR24_ROOT/tools/worker.py" <<'PY'
import hashlib, json, os, pathlib, runpy, sys
import torch_npu
assert (os.environ['WORLD_SIZE'], os.environ['LOCAL_WORLD_SIZE']) == ('64', '8')
import deep_ep
from deep_ep._native import require_native
core = require_native('PR24 precision worker preload')
from deep_ep_experimental.megamoe import _C
identity = dict(rank=os.environ['RANK'], prefix=sys.prefix)
for name, module in (('deep_ep', deep_ep), ('core', core), ('megamoe', _C)):
    path = pathlib.Path(module.__file__).resolve()
    if not path.is_relative_to(pathlib.Path(sys.prefix).resolve()):
        raise RuntimeError(f'Wrong installed {name}: {path}; prefix={sys.prefix}')
    identity[name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
kernel = pathlib.Path(_C.__file__).resolve().with_name('libmegamoe_kernel.so').resolve()
mapped = set()
for line in pathlib.Path('/proc/self/maps').read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and pathlib.Path(fields[5].removesuffix(' (deleted)')).name == kernel.name:
        if fields[5].endswith(' (deleted)'):
            raise RuntimeError('Loaded MegaMoE kernel has been deleted')
        mapped.add(pathlib.Path(fields[5]).resolve())
if mapped != {kernel} or not kernel.is_relative_to(pathlib.Path(sys.prefix).resolve()):
    raise RuntimeError(f'Wrong loaded MegaMoE kernel: {mapped}; expected {kernel}')
identity['megamoe_kernel'] = dict(path=str(kernel), sha256=hashlib.sha256(kernel.read_bytes()).hexdigest())
expected_pair = os.environ['P1_EXPECT_PAIR']
if expected_pair not in ('0', '1') or bool(_C.w8a8_dispatch_pair) != bool(int(expected_pair)):
    raise RuntimeError(f'Wrong dispatch_pair: {_C.w8a8_dispatch_pair}; expected {expected_pair}')
if _C.timer_enabled:
    raise RuntimeError('Precision worker requires the perf wheel (Timer OFF)')
identity.update(dispatch_pair=bool(_C.w8a8_dispatch_pair), timer_enabled=bool(_C.timer_enabled),
                launch_barrier=bool(_C._get_bench_launch_barrier()))
print('P1_NATIVE_IDENTITY ' + json.dumps(identity, sort_keys=True), flush=True)
repo = pathlib.Path(os.environ['DEEPEP_REPO'])
sys.path.append(str(repo))
runpy.run_path(str(repo/'experiments/megamoe/tests/w8a8/run_training.py'), run_name='__main__')
PY
```

worker 必须在添加源码路径和 `runpy` 之前预载并核验 wheel 的 `deep_ep`、core 和 MegaMoE；`run_training.py` 自己会将源码目录插到 `sys.path` 首位，仅在外层使用 `append` 仍可能加载源码 core。

每节点设置各自的 `NODE_RANK=0..7`、`LOCAL_IPV4`、`NET_IF`；所有节点使用同一个 node0 的 `MASTER_ADDR`、端口和 `PREC_ID`。下面占位符必须替换成真实通信网络参数。端口及紧邻端口都需空闲、可达。

```bash
export NODE_RANK=0
export LOCAL_IPV4='<本节点通信IPv4>'
export NET_IF='<该IPv4对应网卡>'
export MASTER_ADDR='<node0通信IPv4>'
export MASTER_PORT=29671
export PREC_ID=precision-r01  # 新实验换 ID；同一实验八节点一致
export P1_EXPECT_PAIR="$PAIR"  # 核对已安装的构建开关，不是运行时开启开关
export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0
export HCCL_IF_IP="$LOCAL_IPV4" GLOO_SOCKET_IFNAME="$NET_IF"
unset HCCL_SOCKET_IFNAME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export HCCL_CONNECT_TIMEOUT=300 SHMEM_UDMA_CONNECT_TIMEOUT_MS=300000
export TORCH_GLOO_LAZY_INIT=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:$((MASTER_PORT + 1))"
prec="$P1_SHARED_DIR/precision/$PREC_ID"
mkdir -p "$prec"
cd "$CHECK_ROOT"
"$CHECK_ROOT/perf/bin/python" -m torch.distributed.run \
    --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --max-restarts=0 \
    "$PR24_ROOT/tools/worker.py" \
    --seq 4096 --hidden 7168 --ffn 2560 --topk 8 --expert-per-rank 8 --seed 20260825 \
    --routing-mode balanced --data-profile random --max-recv-tokens 32768 \
    --weight-quant 2d --save-gmm1-output mxfp8 --no-save-dispatched-x \
    --shared-expert fused --shared-backward fused --shared-precision mxfp8 \
    --shared-activation fsdpturbo-clipped --save-shared-gate-up \
    --topk-weight-dtype bf16 --topk-weight-values bf16-rounded \
    --swiglu-limit 10 --routed-scaling-factor 2.5 \
    --forward-dispatch mte --forward-combine mte \
    --backward-redispatch udma --backward-dispatch udma --backward-combine mte \
    --skip performance --reverse-check --output "$prec" \
    2>&1 | tee "$prec/node-$NODE_RANK.log"
```

八个节点须协调启动同一次实验，全部退出后检查日志和资源释放。切换 `PAIR=1` 时重新执行第 5 节、确认环境路径，再跑第 6 节；不能只改 `PAIR` 而仍调用 pair0 的 Python。

两版均完成后，在任一能读取共享目录的 CPU 环境比较：

```bash
"$PYTHON" - "$PR24_ROOT" "$PREC_ID" <<'PY'
import json, pathlib, sys
root, rid = pathlib.Path(sys.argv[1]), sys.argv[2]
names = {'y','dx','dtopk_weights','dw1','dw2','shared_dw1','shared_dw2','counts'}
reports = [json.loads((root/f'pair{i}/precision/{rid}/report.json').read_text()) for i in (0,1)]
by_rank = []
for report in reports:
    assert report['ep'] == 64 and report['passed'] is True
    rows = report['ranks']
    assert len(rows) == 64 and {r['rank'] for r in rows} == set(range(64))
    by_rank.append({r['rank']: r for r in rows})
for rank in range(64):
    a, b = (d[rank] for d in by_rank)
    for row in (a,b):
        assert set(row['output_sha256']) == names
        assert set(row['bitwise_equal']) == names and all(row['bitwise_equal'].values())
        assert row['reverse_microbatches_passed'] is True
        assert [v['index'] for v in row['reverse_microbatches']] == [2,1,0]
    assert a['output_sha256'] == b['output_sha256'], rank
    for x,y in zip(a['reverse_microbatches'], b['reverse_microbatches'], strict=True):
        assert set(x['output_sha256']) == names == set(y['output_sha256'])
        assert set(x['bitwise_equal']) == names == set(y['bitwise_equal'])
        assert all(x['bitwise_equal'].values()) and all(y['bitwise_equal'].values())
        assert x['output_sha256'] == y['output_sha256'], (rank,x['index'])
print('PASS: 64 ranks × 8 outputs, plus 3 reverse-order microbatches')
PY
```

报告中 `dtopk_weights` 对应通常所称的 dP。这验证固定均衡输入及三个逆序 microbatch；不等于已经覆盖随机/偏斜路由、空专家和全部尾块回归。检查失败时保留首个差异，不进入性能结论。

## 7. 使用仓库入口跑 kernel、Event 和 Timer

精度通过、整组资源可用后，每节点设置选定版本与本次运行参数，协调启动同一 run。所有节点同一 SHA、同一 PAIR、同一 run ID；不要复用失败或已完成的 ID。

```bash
export P1_SHARED_DIR="$PR24_ROOT/pair$PAIR"
export P1_EXPECT_PAIR="$PAIR"
export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0
export P1_RUN_ID="pair${PAIR}-measure-r01"
export P1_UDMA_MASK=12
export P1_TRACE_RANKS=0,36,44,56
export MASTER_PORT=29771  # 脚本使用连续六个端口，请预先确认空闲
bash "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" \
    run "$NODE_RANK" "$LOCAL_IPV4"
```

脚本依次执行：

1. **Kernel**：perf wheel、warmup=2、loops=12。
2. **Event**：perf wheel、microbatches=3、warmup=2、loops=4，共 12 个样本。
3. **Timer**：timer wheel、warmup=0、loops=1，包含打点开/关结果一致性检查。

公共脚本的 `P1_EXPECT_PAIR` 可省略；本 PR 对照显式设置为 `0/1`。设置其他值（含空串）会失败；设置后环境探针和每个 worker 都核对实际开关，所有 worker 都按 perf/timer 阶段核对 Timer，并输出 `P1_NATIVE_IDENTITY`（rank、模式、路径、SHA256）。这些运行时变量只校验产物，不能把 pair0 wheel 变成 pair1。

入核 barrier 与 `DISPATCH_PAIR` 是两个独立开关：新版用默认关闭的 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=0/1`，在 MegaMoE `_C` 导入时只读取一次。先重建新版 native；此后切换环境并启动新进程即可，旧 wheel 不会因设置该变量而生效。此流程 kernel/capture 的 `device` benchmark 临时开启 barrier、退出后恢复，Event 沿用环境初值；pair0/pair1 正式对照显式保持该初值为 `0`。独立整网 OFF/ON 诊断见[整网接入说明](../../../docs/train-w8a8-notes/MegaMoE-整网训练接入配置.md)，不能与 pair 开关同时改变后归因。

barrier 在当前计算流调用 SHMEM `barrier_all_on_stream`，要求已初始化的同一 SHMEM 域全部 PE 与 EP 组匹配并同序参与；不保证精确同时入核，也不校准跨 rank 时钟。整网或调用级 step/Event 包含 barrier 等待，单融合 kernel Duration 排除独立 barrier。launcher 的身份行记录 `launch_barrier` 有效初值；旧 wheel 无 getter 时为 `null`，不能当作新版诊断支持。此开关不作为永久推荐训练默认值。

该 barrier 覆盖 W8A8 训练和 BF16 Plan 前/反向（包括 BF16 `need_grad=False` 的 forward），不覆盖 W4A8/W8A8 推理入口。对应 `SymmBuffer` 将有效状态加入已有 `collective_check`，在 SHMEM 初始化前核对各 rank 一致，不新增 collective；构造之后的动态 setter 切换仍要求值和调用顺序一致。设备、图捕获与 PP 调度兼容性尚未由本次主机检查证明。

`P1_TRACE_RANKS` 控制导出哪些 rank 的可视化，不减少 64 rank 原始 Timer 数据采集。需要全部 rank 的合并可视化可设置 `0-63`，但文件会明显增大。

关闭版 A、开启版 B 应在同组节点串行重复对照；例如两轮独立 ABBA，各次均使用新 run ID。不能拿另一机柜或旧版本成绩作唯一对照。Timer 数据只诊断流水，正式 MFU 使用 perf 的 kernel 样本。

## 8. 原始证据与等待事件导出

运行根目录：`$P1_SHARED_DIR/runs/$P1_RUN_ID/`。

| 路径 | 内容 |
|---|---|
| `summary.json` | 整理后的 kernel / Event 统计及身份 |
| `kernel/report.json` | 64 rank 原始 kernel 样本 |
| `event/report.json` | Event 样本 |
| `capture/report.json` | Timer 检查；确认 64 rank 的 `timer_exact` 均为 true |
| `capture/timer/rank_*_forward_time.bin` | 每 rank 原始前向 Timer |
| `capture/timer/rank_*_backward_time.bin` | 每 rank 原始反向 Timer |
| `node-0` 至 `node-7` | 各阶段日志、环境与配置收据 |
| `perfetto/`、`perfetto-slowest/` | 脚本导出的可视化 |

默认导出关闭等待事件。用第 5 节对应版本的 timer 环境重新导出：

```bash
run="$P1_SHARED_DIR/runs/$P1_RUN_ID"
cd "$CHECK_ROOT"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$CHECK_ROOT/timer/bin/python" \
    -m deep_ep_experimental.megamoe.timer.bf16 "$run/capture/timer" \
    --ranks 0,36,44,56 --include-wait --output-dir "$run/perfetto-with-wait"
```

`--include-wait` 只能导出已记录的事件，不能补出未采集的逐 peer、flag 地址或 detail 信息。此流程的 timer wheel 是 **detail OFF**；如需新的 detail 打点，必须另定采集改动并独立构建，不能称当前数据已包含它。未校准的不同 rank 时钟不能直接拼成统一绝对时间轴。

即使有一份记录源码、产物和运行来源的整网 trace，也不足以单独将等待或性能差异归因于硬件。

## 9. 怎样判断是否值得保留

同时确认三层证据：

1. **构建身份**：八节点实际加载的 SO 路径/哈希、开关值、Timer 状态与冻结提交匹配。
2. **调用命中**：本次 tiling 满足门控；trace 中实际出现预期的连续 Dispatch，再补 Combine 服务。不是每一段都必然有 C 事件。
3. **收益与正确性**：逐 bit 全通过；输入 ready、wave5/7/9 的 AIC 等待、最后 Dispatch 改善，并且没有被最后 Combine 或屏障拖尾抵消；完整前向稳定变快，反向不回退。

每次调用先取 64 rank 最大 kernel 时长，再对 12 次样本求 P50/P95。现有脚本的 `summary.json` 给出 P50 和 MFU；P95 需从 `kernel/report.json` 原始样本补算并记录所用分位数方法。MFU 分母固定单卡 864 TFLOP/s，含共享专家：

```text
前向有效 FLOPs = 6 × 4096 × 7168 × 2560 × 9
反向有效 FLOPs = 2 × 前向有效 FLOPs
前向 MFU(%) = 4.69762048 / 前向 kernel P50(ms) × 100
反向 MFU(%) = 9.39524096 / 反向 kernel P50(ms) × 100
```

不要平均各 rank 的 MFU，也不要用 Event 或 Timer 时间替代正式 kernel P50。90% 目标按未舍入公式计算；一次筛查不能称为两轮正式 ABBA 验收。

最终归档：源码 SHA、构建日志/配置、四个 wheel 及 SHA256SUMS、八节点 SO 身份、节点/rank 拓扑、原始精度报告、原始逐 rank 计时、Timer 二进制、导出命令、全部退出码与资源释放检查。若报错或退化，关闭开关并加载 pair0 产物即可回到同提交的原轮转顺序。

## 10. 对应源码

- [机制说明](https://github.com/meng-jia/DeepEP/blob/bf9e3d454679897a6c6fdb1ef7b799ea4b38d983/experiments/megamoe/docs/ep64_dispatch_pair.md)
- [EP64 构建与运行脚本](../scripts/run_p1_ep64.sh)（使用第 3 节冻结的实际 `PR24_SHA`，不要使用固定实现提交中的旧脚本）
- [训练精度/计时入口](https://github.com/meng-jia/DeepEP/blob/bf9e3d454679897a6c6fdb1ef7b799ea4b38d983/experiments/megamoe/tests/w8a8/run_training.py)
- [前向调度实现](https://github.com/meng-jia/DeepEP/blob/bf9e3d454679897a6c6fdb1ef7b799ea4b38d983/experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp)

本文没有执行其中的设备命令，也没有修改 PR 或恢复任何优化队列。
