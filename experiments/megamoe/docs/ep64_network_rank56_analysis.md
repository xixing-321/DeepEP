# rank56 “整网”trace 离线分析

用户确认该文件来自整网运行中的 MegaMoE 算子，不在柜9。文件记录的是 rank56 的一段前向和一段反向融合 MoE 内部埋点，不包含整模型完整时间线。可见反向包络约为前向的 1.890 倍；反向后段 AIC DW1、AIV Combine、同步和 Unpermute 值得优先定位，但事件排序不足以证明关键路径。

输入：`C:\prof\megamoe_mxfp8\1206_ep64_整网\rank_56_trace——1206.json`；15,410,441 bytes；SHA256 `325f113ce2f42697902062fe80c4a78e1614ad7c744f42df213eb126cde0b3b4`。
设备、源码、加载 native 和真实 exporter 身份均为 UNKNOWN；用户已说明不是柜9。本报告不把其他样本的身份、性能或授权移植到此文件。

## 结构、单位与统计口径

共有 25,212 个事件、35 个 family，全部为 Chrome complete event `ph=X`。仅 `aic_op`、`aiv_op`、`dependency_wait` 三类；所有事件 `rank=56` / `pid=rank56`。每个 phase 都有 32 条 AIC 和 64 条 AIV 埋点轨道。
无 flow 事件、正式 kernel launch/complete、KERNEL_TIMING、框架 step/layer 边界；事件均属融合 MoE，未记录 Attention、Norm、embedding、优化器等整模型算子。peer_rank 标签涵盖 0–63 只支持路由标签范围，不证明收集了 64 个 rank。

`displayTimeUnit=ns` 只是显示提示。逐项验证全部事件满足 `dur×1000=end_cycle-start_cycle`，且 `start_cycle-ts×1000=251208758904297`，前反向共用同一偏移；GMM 工作片段及 WAIT 片段也分别满足，没有发现把父包络 cycle 重用于切分子段。本文统一以 TU（导出 ts/dur 的数值单位）计时。若确认真实 exporter 采用已知 `CYCLE_TO_US=1000.0` 约定且时钟一致，表内数值可读作 µs；实际 exporter SHA/硬件频率当前未核验。

对照源码：`experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16/protocol.py:13` 定义 `CYCLE_TO_US=1000.0`，本次读取文件 SHA256 为 `53006a3824c6e97ed251f4a17275c13c10eb12275c762e2d6ef3265723a9f2e6`。这支持换算约定，不能证明本 trace 实际由该版本导出。

- 累计：所有事件 dur 相加，会累加不同核并发时间，也可能累加同轨重叠。
- 并集：跨所选全部轨道的事件时间区间并集；同一时刻至少有一条所选记录即计入。
- 包络：首条记录开始至末条记录结束，包含中间缺口。
- 轨道空白：phase 包络内没有所选轨道事件覆盖的时间；它不是硬件 idle。非 wait 埋点也不是硬件 busy，可能包含内部阻塞、搬运或聚合片段间隙。

| 范围 | 事件数 | 累计 TU | 并集 TU | 包络 TU | 绝对起止 TU |
|---|---:|---:|---:|---:|---|
| forward | 13708 | 471807.079 | 6717.509 | 6731.648 | 66.083–6797.731 |
| backward | 11504 | 942756.486 | 12718.796 | 12725.829 | 539808.655–552534.484 |

前向末尾至反向首条记录之间有 **533010.924 TU** 无记录，可能含未记录模型工作、调度或其他内容，不能当设备空泡。整文件包络也不是整模型一步时延。

## 各阶段

所有起止均相对各自 phase 首事件。不同 stage 的并集与包络不能相加作为阶段总时长。

### forward

| family | N | 累计 TU | 并集 TU | 包络 TU | 起–止 TU |
|---|---:|---:|---:|---:|---|
| AIC_SHARED_GATE_UP | 32 | 11577.759 | 365.201 | 365.201 | 0.000–365.201 |
| AIV_INIT_ROUTING | 32 | 1558.437 | 51.777 | 51.777 | 0.354–52.131 |
| AIV_INPUT_CROSS_RANK_SYNC | 32 | 6428.081 | 216.493 | 216.493 | 35.377–251.870 |
| AIV_COUNT_EXCHANGE | 32 | 74.379 | 3.911 | 3.911 | 249.798–253.709 |
| AIV_DISPATCH | 2336 | 125035.982 | 5557.138 | 5557.138 | 254.595–5811.733 |
| AIC_GMM1 | 784 | 128449.036 | 5629.810 | 5711.736 | 360.858–6072.594 |
| AIC_GMM1_WAIT | 128 | 4471.274 | 450.198 | 4487.262 | 364.286–4851.548 |
| AIV_SHARED_SWIGLU | 2560 | 14186.428 | 575.642 | 736.159 | 372.999–1109.158 |
| AIV_SWIGLU | 2560 | 46141.537 | 3851.063 | 5621.021 | 492.893–6113.914 |
| AIC_GMM2 | 828 | 51649.004 | 3836.645 | 5466.554 | 724.944–6191.498 |
| AIC_GMM2_WAIT | 128 | 98.397 | 45.668 | 4428.524 | 727.234–5155.758 |
| AIV_COMBINE | 4096 | 56176.528 | 5507.289 | 5537.563 | 866.509–6404.072 |
| AIC_SHARED_DOWN | 32 | 6869.546 | 272.767 | 272.767 | 6136.125–6408.892 |
| AIV_FINAL_CROSS_RANK_WAIT | 64 | 4147.788 | 65.462 | 65.462 | 6423.031–6488.493 |
| AIV_UNPERMUTE | 64 | 14942.903 | 243.717 | 243.717 | 6487.931–6731.648 |

### backward

| family | N | 累计 TU | 并集 TU | 包络 TU | 起–止 TU |
|---|---:|---:|---:|---:|---|
| AIC_BW_SHARED_INPUTS | 32 | 7591.585 | 242.407 | 242.407 | 0.000–242.407 |
| AIV_BW_GATHER | 64 | 7078.988 | 116.184 | 116.184 | 0.030–116.214 |
| AIV_SYNC_WAIT | 192 | 67787.813 | 1842.293 | 12623.256 | 102.573–12725.829 |
| AIV_BW_SHARED_SWIGLU | 32 | 18339.689 | 585.191 | 585.191 | 118.329–703.520 |
| AIV_BW_DISPATCH | 832 | 54702.599 | 3240.732 | 8931.614 | 150.887–9082.501 |
| AIC_BW_SHARED_GRADS | 32 | 33529.582 | 1079.443 | 1079.443 | 230.668–1310.111 |
| AIV_BW_REDISPATCH_X_SUBMIT | 128 | 3185.501 | 1702.021 | 5478.243 | 917.273–6395.516 |
| AIV_BW_REDISPATCH_X_WAIT | 128 | 1235.032 | 643.426 | 5492.890 | 988.876–6481.766 |
| AIV_BW_REDISPATCH_X_READY | 128 | 92.906 | 78.861 | 6658.514 | 1074.290–7732.804 |
| AIC_BW_DHP_WAIT | 1280 | 19840.404 | 1423.199 | 2188.563 | 1239.557–3428.120 |
| AIC_BW_DHP | 1280 | 47062.904 | 2061.554 | 2220.175 | 1241.936–3462.111 |
| AIV_BW_SWIGLU_GRAD | 2560 | 181242.584 | 6838.596 | 7319.587 | 1282.746–8602.333 |
| AIV_BW_REDISPATCH_X | 152 | 7607.604 | 2652.463 | 5729.308 | 2002.647–7731.955 |
| AIC_BW_DW2 | 128 | 46954.516 | 1603.647 | 5469.270 | 4022.954–9492.224 |
| AIC_BW_DX | 128 | 100569.012 | 3349.992 | 5890.413 | 4392.192–10282.605 |
| AIV_BW_COMBINE_MTE | 4032 | 191294.199 | 6791.356 | 6791.356 | 5188.268–11979.624 |
| AIC_BW_DW1 | 216 | 95378.600 | 3301.108 | 6605.979 | 5193.792–11799.771 |
| AIV_BW_COMBINE_LOCAL | 64 | 531.783 | 212.248 | 5195.717 | 6691.877–11887.594 |
| AIV_BW_DP_REDUCE | 32 | 32481.995 | 1092.467 | 1092.467 | 9500.347–10592.814 |
| AIV_BW_UNPERMUTE | 64 | 26249.190 | 440.101 | 440.101 | 12271.691–12711.792 |

## AIC/AIV 轨道空白与明确等待

“轨道累计”将每条轨道各自的区间并集相加，分母是轨道数×该 phase 包络。该口径只衡量记录覆盖，不是利用率。全体无工作标记表示所有该类型轨道同时没有非 wait 记录；其中可能仍有 wait 标记。

| phase / 类型 | 轨道数 | 非 wait 轨道累计 TU | wait 轨道累计 TU | 两类重叠 TU | 无事件轨道累计 TU | 占轨道包络 | 全体无工作标记 TU |
|---|---:|---:|---:|---:|---:|---:|---:|
| forward AIC | 32 | 198545.345 | 4569.671 | 0.000 | 12297.720 | 5.71% | 361.607 |
| forward AIV | 64 | 264544.275 | 4147.788 | 0.000 | 162133.409 | 37.63% | 85.099 |
| backward AIC | 32 | 331086.199 | 19840.404 | 0.000 | 56299.925 | 13.83% | 1645.522 |
| backward AIV | 64 | 522807.038 | 69022.845 | 0.000 | 222623.173 | 27.33% | 308.249 |

| phase / wait family | 累计 TU | 并集 TU | 包络 TU |
|---|---:|---:|---:|
| forward AIC_GMM1_WAIT | 4471.274 | 450.198 | 4487.262 |
| forward AIC_GMM2_WAIT | 98.397 | 45.668 | 4428.524 |
| forward AIV_FINAL_CROSS_RANK_WAIT | 4147.788 | 65.462 | 65.462 |
| backward AIC_BW_DHP_WAIT | 19840.404 | 1423.199 | 2188.563 |
| backward AIV_BW_REDISPATCH_X_WAIT | 1235.032 | 643.426 | 5492.890 |
| backward AIV_SYNC_WAIT | 67787.813 | 1842.293 | 12623.256 |

反向 AIV_SYNC_WAIT 以 task_id 0/1/2 分组如下。这只是本文件的局部分组，不能把 task_id 当全局唯一依赖 ID。

| task_id | N | 累计 TU | 并集 TU | 起–止 TU |
|---|---:|---:|---:|---|
| 0 | 64 | 434.658 | 15.303 | 102.573–117.876 |
| 1 | 64 | 64672.671 | 1740.396 | 10524.262–12264.658 |
| 2 | 64 | 2680.484 | 86.594 | 12639.235–12725.829 |

AIV_INPUT_CROSS_RANK_SYNC 标记为 is_wait=false，因此不能仅靠 wait=true 汇总排除其同步等待。Dispatch/Combine 的名字不能把记录时长直接归于链路传输，也不能区分 DMA、提交、轮询或远端依赖。

## 聚合片段与尾部

反向 600 个事件带 active_us/recorded_fragments，只有 DW1 的 136 个事件 recorded_fragments>1。DW1 共 216 个包络记录，累计 95378.600 TU；active_us 字段和 94749.140，差额 629.460（按相同导出换算约定）。片段总数 1200；缺少每个片段时间戳，无法将差额定位到哪一处空隙。其余带 active_us 的单片段记录 dur 与 active_us 相等。AIV_BW_DISPATCH 的 832 条事件中只有 128 条有 active_us，不能拿这 128 条 active_us 和整个 family 的 dur 比较。

前向最后一个 routed GMM2 结束后仍有 **540.150 TU** 记录尾部。shared-down 比最后 GMM2 晚结束 217.394 TU，比 Combine 晚 4.820 TU；shared-down 完成后到 phase 结束还有 322.756 TU，包含最终 cross-rank wait 与 Unpermute。shared-down 与末段 routed GMM2 存在跨核时间重叠，不能描述为所有核完全串行。

反向最后 DW1 后到 phase 末还有 **926.058 TU**；Combine_MTE 比 DW1 晚结束 179.853 TU，最后 Combine_MTE 至第一条 Unpermute 间隔 292.067 TU，该区间有同步等待记录。最后 Unpermute 后仍有 14.037 TU 同步尾部。不同轨道终点先后不建立生产者/消费者依赖。

对照仓 `mega_moe_w8a8_backward.hpp:327` 的 RankFence 与 `stage/mega_moe_w8a8_schedule_backward.hpp:139` 的 SourceFenceForSharedReplay 都使用 AIV_SYNC_WAIT，范围同时涵盖本地 PipeBarrier/SyncAll 和 peer 通知/等待。因此即便匹配该实现，也不能把整个同步区间归于跨 rank 链路；实际 trace 源码身份尚未匹配。task1 的 1740.396 TU 并集包含各轨道早到后的等待，不能全数视为可回收收益。

每条轨道的覆盖与最长空白、每类型全体无事件/无工作标记区间在 summary.json 中可复核。反向聚合包络会遮蔽部分真实片段空隙，所以这些空白量不能用来宣称完整空泡已被测出。

## 三个可证伪假设与唯一优先改造

1. 前向 Dispatch 就绪偏晚造成部分 GMM1 等待。支持：存在 GMM1_WAIT，Dispatch 与主计算交叠；缺少匹配的 ready→consume 依赖。证伪：补齐相同 task/expert/row 的完成依赖后，等待来源不是 Dispatch，或等价提前数据就绪仍不降低正式前向最慢 rank 时延。
2. 前向 shared-down 的启动时机限制尾部。支持：它在末段启动且晚于最后 routed GMM2/Combine 完成。证伪：依赖证明其开始前输入尚未就绪，或提前合法调度后正式前向时延无改善、瓶颈转移且总时延不变。
3. 反向 DX/DW1 与 Combine_MTE 尾部的排程限制最终同步释放。支持：DW1 在所记录的 AIC family 中最后结束，其后仍有 Combine_MTE 和较长 AIV_SYNC_WAIT task1；缺少全 rank 依赖无法判定等待本 rank 还是远 rank。DW1 并非整个反向最后的事件，不能认定其一定主导收尾。证伪：完整依赖显示其不在最终同步路径，或只缩短这些本地阶段而最慢 rank 正式反向时延不变。

唯一优先改造建议：先在真实源码/导出器确认后的诊断构建中，补齐反向末段 DW1 原始片段、Combine submit/complete、同步 ready/release 的稳定关联 ID 与时间戳，并配套所有 rank 的正式 KERNEL_TIMING。该改造只为证伪假设 3；当前证据不足以直接推荐调整调度、通信实现或精度。保持诊断默认关闭并对照关闭/开启计时以量化扰动。

## 验证范围与恢复入口

本次 PASS 仅为离线 JSON 结构、全部 cycle/ts/dur 一致性及区间运算自校验。正式前反向 kernel 时延、MFU、真实 busy、整模型性能、all-rank 关键路径均不可由此文件得出；数值正确性、设备实验、训练质量 NOT_RUN。解析器不访问设备或远端，也不操作 PR。

恢复时先核对 summary.json 中输入 SHA256，再提供真实 exporter/源码/loaded-native/run receipt 身份和正式 KERNEL_TIMING；现有原始 trace 不变。可复算命令：

从仓库根目录运行：

```powershell
python experiments/megamoe/scripts/analyze_network_trace.py "PATH_TO_TRACE.json" --out "OUTPUT_DIRECTORY"
```

脚本仅接受本报告 SHA256 锁定的输入，拒绝其他 trace，以免沿用本样本专有结论。只在指定输出目录（默认脚本目录）生成 summary.json 和 REPORT.md；Python 标准库即可运行。
