# MegaMoE 整网训练接入配置

整网训练使用含运行时 launch-barrier 接口的冻结源码（当前变更位于 PR24）。**编进 UDMA，设备打点设为 OFF，W8A8 B7 调优项用常规值；运行时启动对齐默认关闭。** 同一训练作业的所有节点使用同一个 wheel。旧 wheel 需要先重建并安装一次，此后整网 OFF/ON 诊断只切换运行环境，不需要两份 wheel。

## 1. 构建正式 wheel

在 Linux / Ascend 950 上，先激活整网实际使用的 Python ≥ 3.11、Torch 和 torch_npu 环境，再加载 **CANN 9.2.0**。

```bash
git clone https://github.com/xixing-321/DeepEP.git
cd DeepEP
git fetch origin refs/pull/24/head
git checkout --detach FETCH_HEAD
git rev-parse HEAD  # 核验含运行时接口并冻结实际 SHA；各节点使用同一提交
source /path/to/cann/set_env.sh

env \
  DEEPEP_BUILD_MEGAMOE=ON \
  DEEPEP_MEGAMOE_UDMA=ON \
  DEEPEP_MEGAMOE_TIMER=OFF \
  DEEPEP_MEGAMOE_TIMER_DETAIL=OFF \
  DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0 \
  DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=0 \
  DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE=0 \
  DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH=0 \
  DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER=0 \
  DEEPEP_MEGAMOE_W8A8_FORWARD_ORDER=0 \
  DEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD=0 \
  DEEPEP_MEGAMOE_W8A8_DATA_STAGES=2 \
  DEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=2 \
  PYTHON="$(command -v python)" \
  bash experiments/megamoe/scripts/build.sh
```

- launch barrier 不再是编译选项，不写入构建配置身份。正常整网默认关闭；`DEEPEP_MEGAMOE_LAUNCH_BARRIER=1` 仅用于独立整网诊断，见第 4 节。旧 wheel 不会因为设置新变量而获得此功能。
- `build.sh` 会构建并安装 `dist/build-*/ascend_deepep-*.whl`，以日志里的 `[BUILD] Installed` 为准。脚本默认开启 Timer，正式构建需按上面的命令显式设为 `OFF`。
- 脚本按依赖锁准备 **SHMEM `89b76a2`** 和 **CATLASS `2b4bd7c`**。选择外部 SDK 时，`SHMEM_ROOT` 和 `CATLASS_ROOT` 指向同一锁定版本的依赖。训练进程统一加载 wheel 自带的 SHMEM。

## 2. 确认训练 worker 加载的 wheel

在实际启动训练的 Python 环境执行。脚本只加载扩展和读取构建信息。

```bash
python -I - <<'PY'
import json, os
from pathlib import Path

import deep_ep
import torch
import torch_npu
from deep_ep_experimental.megamoe.api import _extension

C = _extension()
info = json.loads(Path(deep_ep.__file__).with_name('_build_info.json').read_text())
build = info['megamoe']

assert build['enabled'] and build['udma']
assert 'bench_launch_barrier' not in build and not build['timer'] and not build['timer_detail']
assert str(build['bf16_forward_schedule']) == '0'
assert str(build['w8a8_pipelined_unpermute']) == '0'
assert all(value == (2 if name in ('DATA_STAGES', 'SCALE_K_BLOCKS') else 0)
           for name, value in build['w8a8_tuning'].items())
assert hasattr(C, 'training_udma_qps')
assert callable(C._set_bench_launch_barrier) and callable(C._get_bench_launch_barrier)
expected_barrier = os.environ.get('DEEPEP_MEGAMOE_LAUNCH_BARRIER', '0')
assert expected_barrier in ('0', '1')
assert C._get_bench_launch_barrier() == (expected_barrier == '1') and not C.timer_enabled
assert (C.bf16_default_udma_stages, C.w8a8_default_udma_stages) == (19, 12)
assert info['shmem']['revision'] == '89b76a211a5229c55f14b86c3f90499c56d98885'
assert build['catlass'] == '2b4bd7cbf7e67ebab23d7d5a99d472c83f90d9a1'

print('MegaMoE:', C.__file__)
print('Torch / torch_npu:', torch.__version__, torch_npu.__version__)
print('SHMEM / CATLASS:', info['shmem']['revision'], build['catlass'])
print('Training masks, BF16 / W8A8:', C.bf16_default_udma_stages, C.w8a8_default_udma_stages)
print('Runtime launch barrier:', C._get_bench_launch_barrier())
PY
```

## 3. 整网运行参数

构造 `SymmBuffer` 时省略五个通信参数，即采用以下正式训练默认值。框架配置里已有这些字段时，核对是否覆盖了默认值。各 EP rank 使用一致的配置。

| 训练类型 | 默认 mask | 前向 Dispatch X | 前向 Combine Y | 反向重传 X | 反向 Dispatch dY | 反向 Combine dX |
|---|---:|---|---|---|---|---|
| BF16 | 19 | UDMA | UDMA | MTE | MTE | UDMA |
| W8A8 | 12 | MTE | MTE | UDMA | UDMA | MTE |

以上是远端传输。`DEEPEP_MEGAMOE_UDMA=OFF` 的构建对应全 MTE。

要复现已测的 P1 训练路径，使用下列运行参数。整网按模型实际 shape、保存策略和路由负载配容量。

| 项目 | BF16 | W8A8 |
|---|---|---|
| 训练入口 | `bf16_mega_moe` | `fp8_fp4_mega_moe` |
| `SymmBuffer` | `mma_type="bf16xbf16", need_grad=True` | `mma_type="fp8xfp8", need_grad=True` |
| 路由 Gate/Up | `gmm1_save_type="bf16"` | `gmm1_save_type="mxfp8"` |
| 共享专家 | `num_shared_experts=1`，传共享 W1/W2 | `num_shared_experts=1, shared_precision="mxfp8"`，传共享 W1/W2 |
| 共享 Gate/Up 与 X 重传 | `save_shared_gate_up=True, save_dispatched_x=False` | `save_shared_gate_up=True, save_dispatched_x=False, dispatch_bf16=False` |

- 按 P1 的全融合路径接入时，`shared_backward` 和 `dispatch_rebuilder` 留空，由反向 kernel 处理共享梯度和 X 重传。框架侧若已有共享反向或重传流程，按该 microbatch 登记相应回调，由回调提供结果，避免重复执行。
- `max_recv_tokens` 要覆盖最繁忙 EP rank 的实际接收行数。P1 均衡、每卡 4096 token、TopK8 时为 32768 行。真实路由下用整网的接收峰值配置。
- 每机 8 个 EP rank 且按节点连续编号时，传 `ranks_per_node=8`。其他分组布局用 `0`。
- W8A8 路由权重用 `prepare_w8a8_weights(w1, w2, weight_quant="2d")` 准备，通过 `prepared_weights=` 传给算子。框架可在同一权重版本内复用量化结果，参数更新后重新准备。

构建与运行依据见 [MegaMoE README](../../experiments/megamoe/README.md) 和 [依赖锁](../../dependencies.lock.json)。

## 4. 整网 OFF/ON 启动偏斜诊断

`DEEPEP_MEGAMOE_LAUNCH_BARRIER` 默认 `0`，仅接受 `0/1`（空串或其他值报错），在 MegaMoE `_C` 导入时读取一次。必须在每个训练 worker 启动、导入 native 之前设置；已经运行的进程不会随环境变量修改自动切换。内部 `_set_bench_launch_barrier(bool)` 可临时覆盖且返回原值，`_get_bench_launch_barrier()` 返回当前有效值。单算子 benchmark 的 `device` 作用域开启、`host` 作用域关闭，退出后都恢复原状态；普通整网训练无需调用这两个内部接口。

使用同一源码、wheel、拓扑、输入、并行组、seed 和训练配置，串行启动独立 OFF/ON 作业。先在全部节点设置下面一行，再用原整网启动命令启动 OFF 作业；全部退出并保留收据后，将值改为 `1`，换独立输出目录并启动 ON 作业：

```bash
export DEEPEP_MEGAMOE_LAUNCH_BARRIER=0  # OFF；第二次独立作业统一改为 1
```

ON 在 W8A8 训练和 BF16 Plan 前/反向融合 kernel 发射前，向当前计算流提交 SHMEM `barrier_all_on_stream`；包括 BF16 `need_grad=False` 的 forward，不覆盖 W4A8/W8A8 推理入口。同一已初始化 SHMEM 域内的全部 PE 必须参与、按相同调用顺序到达，且域成员必须与相应 EP 组匹配；仅修改部分 rank、遗漏反向或交错不一致的多组调用可能无法完成。不能把一个框架 process group 当作自动约束 SHMEM 域的条件。该同步减少前序提交和到达偏斜，不保证所有 rank 精确同时入核，也不做跨 rank 时钟校准。

新版 BF16（包括 `need_grad=False`）与 W8A8 训练在构造 `SymmBuffer` 时，将 getter 返回的有效 `launch_barrier` 状态加入已有 `collective_check` 配置，在 SHMEM 初始化前核对各 rank 一致，不新增 collective。旧库没有 getter 时记为 `None`，不能据此宣称支持新环境变量。该预检只检查构造时状态；之后通过 setter 切换仍须全部参与 rank 保持一致的值和调用顺序。

完整 step 时间和包住调用的 Event 区间包含该 barrier 及其等待；profiler 单独提取的融合 kernel Duration 不包含独立 barrier kernel。逐轮报告最慢 rank 的 step/Event、前向/反向融合 kernel、barrier 时长，以及数值/梯度检查；保留有效 runtime 状态、调用顺序、SHMEM/EP 组成员、原始 trace 与退出码。只见融合 kernel 变短，不能据此声称整步提升，也不能单凭 OFF/ON 差异归因硬件。没有校准时，各 rank trace 只支持各自时钟域内的判断。

此开关用于诊断，并不作为永久推荐的整网训练配置。诊断结束后，常规作业恢复 `0` 或取消该变量，再启动新进程；整网数值、性能及训练质量仍需独立验证。当前主机测试不证明设备、图捕获或 PP 调度兼容性，这些范围均需单独验证。
