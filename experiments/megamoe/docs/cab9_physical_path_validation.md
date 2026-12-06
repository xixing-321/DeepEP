# 柜 9 物理路径最小对照方案

核对日期：2026-12-06。本文仅离线设计；本聊天负责审核，另一执行任务是唯一设备提交者。本文没有连接设备、启动或恢复实验、改变队列、创建控制器或测试程序。以下阶段均为 **NOT_RUN**，物理链路归因、设备精度和性能结论均为 **UNKNOWN**。

目标是在固定原算法下区分：单条远端读取路径已经慢、原并发才出现争用、接收或源端 GEMM/HBM 争用，并检查它们能否解释完整前向的最后 Dispatch、Combine 和末屏障尾部。只先测四个接收节点的卡 0/4，按结果扩展，不做全部源目的卡的笛卡尔穷举。

## 1. 证据边界与本轮固定项

当前截图线索是：更换逻辑 rank 后慢现象仍随 `177.42.25.1`、`177.42.26.1`；接收卡 4 读取远端卡 4–7 较慢，接收卡 0 读取远端卡 0–3 较慢。截图中的 Health OK、CRC/FEC 为 0 只说明所显示检查正常；缺少与慢窗口重合的端口增量，不能排除拥塞、回压或共享资源争用。截图不是单路径带宽实测，也没有独立证明源卡和路由在换 rank 前后完全相同。

“整网 rank 56”来自另一套系统，不能作为柜 9 的节点、卡位、慢路径或时钟证据。柜 9 的 rank 56 只有在本次拓扑收据映射后才有物理含义。历史柜 9/柜 11的 MFU 仅作背景，不作为本轮物理归因或 PR24 收益。

执行前在收据中二选一，并保持整轮唯一：

| 算法身份 | 必须固定的产物 | 禁止的混用 |
|---|---|---|
| 原基线 | `7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1`，该版本匹配的 perf/timer wheel | 不与 PR24 pair0 的样本拼成一个版本 |
| PR24 原顺序 | `bf9e3d454679897a6c6fdb1ef7b799ea4b38d983`，构建开关 `DEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR=0`，匹配的 perf/timer wheel | 不引入 pair1，不用旧基线二进制代替此 pair0 |

完整 kernel 保持 EP64、M4096/H7168/F2560/TopK8、每卡 8 路由专家与融合共享专家、balanced/random/seed20260825、max_recv_tokens32768、2D MX 权重、BF16 舍入 TopK weight，以及原前反向语义。显式 mask12；前向 Dispatch/Combine 为 MTE，反向重传 X/dY Dispatch 为 UDMA、dX Combine 为 MTE。保留 `scratchWaveSlots=0`、7 个 M256 组/wave、32 owner，原 `D16 C2 D16 C2 D16 C2 D8 C2` 顺序；C2 是最多两组的服务机会，不保证两组完成。

不改变 peer/owner、wave、Dispatch 16 行批、Combine 配额、归约顺序或完整 kernel 的并发安排来“修好”本轮结果。独立微基准用于隔离变量，其结果不能替代完整 kernel 验收。

新版本支持运行时 `DEEPEP_MEGAMOE_LAUNCH_BARRIER=0/1`，默认0；本轮物理路径对照先固定该设置与每阶段实际状态，不能在慢/快节点间使用不同值。既有完整算子device采样会临时开启前置barrier，host采样临时关闭；这与整网的OFF/ON诊断是不同实验。微基准不新增逐peer barrier来改变原并发。只有完整整网的额外OFF/ON对照才切换此变量，并单列barrier和整步耗时。

### 固定消息：7392 字节/行，不是 7392 行

有效 data+scale 载荷为 `7168 + 7168/32 = 7392 B/行`，16 行为 `118272 B`。保留这个载荷和 16 行批，并单列实际请求字节，不能把两者混写：两个冻结提交的 `CreateQuantProcessConfig` 在 `TopkWeightsPrefetch` 下还附加 `Align32(TopK × sizeof(float)) = 32 B/行`；该路径的源码预期 `wireBytes=7424 B/行`，16 行 `118784 B`。最终须用实际调用模板、tiling/布局和请求记录核对，不能靠截图文字确定 wire 字节。

同一对照内保持行地址列表、对齐、步长、请求拆分、数据内容哈希与完成条件一致；7392 B 是有效载荷，7424 B 是上述含权重记录的请求长度，链路线上字节还可能有协议开销。若已有微基准只能测 7392 B 裸 data+scale，将其明确标为“7392 B 组件测试”，不得声称完全复现生产 Dispatch。

## 2. 先冻结物理端点，后解释 rank

下表只给出原基线排序的参考 rank。当前真实映射必须由运行 worker 和设备收据重建；表中的卡位不能直接等同逻辑 `local_rank` 或运行时 device ordinal。

| 角色 | 接收节点 SSH IP | 原基线通信 IP | 参考 node rank | 参考 global rank：卡 0 / 卡 4 |
|---|---|---|---:|---:|
| 对照 C22 | `177.42.22.1` | `172.27.9.102` | 2 | 16 / 20 |
| 疑似 T25 | `177.42.25.1` | `172.27.9.105` | 4 | 32 / 36 |
| 疑似 T26 | `177.42.26.1` | `172.27.9.106` | 5 | 40 / 44 |
| 对照 C27 | `177.42.27.1` | `172.27.9.107` | 6 | 48 / 52 |

首先匹配两组截图/原运行收据的物理源节点，再选择共同源节点 `S`，优先使用截图原实验中可核实的源节点；它不得是上述四个接收节点，避免远端对照意外变成机内路径。首轮固定 `S` 的真实卡 0 和真实卡 4，作为远端 0–3/4–7 组的筛查代表；其结果不能外推为该组其余卡已经验证。源节点 IP、设备身份未知时先补收据，不自动用某个逻辑 peer 代入。若截图包含多个物理源节点，首轮只选择一个共同源；复现后再按第 4 节扩展。表中地址和任意物理源目的路径的当前可达性均为 **UNKNOWN**，直到执行者实际预检和对应路径测试完成。

每个参与端点至少记录如下字段，并保存采集时间、采集方式和原始输出引用：

| 字段组 | 必填字段 / 允许的缺失语义 |
|---|---|
| 实验和进程 | `run_id, iteration_id, phase, system_id, cabinet=9, hostname, pid, global_rank, node_rank, local_rank, visible_devices` |
| 物理设备 | `ssh_ip, communication_ip, physical_card_slot, runtime_device_ordinal, real_npu_id, pci_bdf_or_stable_device_id`；至少一个稳定设备标识须可交叉核验 |
| 源与目的 | `src_endpoint_id, dst_endpoint_id, direction=remote_read, src_node, src_device_id, dst_node, dst_device_id`；两侧身份必须齐全 |
| 端口/路由 | `device_to_port_mapping, local_port_id, peer_port_or_switch_mapping, mapping_evidence`；不可见写 `UNKNOWN`，不能把管理 IP 或通信网卡名字当成已证实数据路径 |
| 软件身份 | `source_sha, wheel_path/hash, worker_loaded_core_path/hash, worker_loaded_megamoe_path/hash, timer/detail, pair, CANN, torch, torch_npu, SHMEM, actual_tiling` |
| 输入与实际工作 | `input_hash, route_hash, src_row_list_hash, request_count, rows, payload_bytes, request_bytes, completion_kind, expected_src_bytes` |

比较前对照 `src_endpoint_id + 稳定设备标识 + 行列表哈希`，而不只比较 `peer_rank`。接收 worker 列出的远端逻辑 rank 要在同一收据中解析成源物理端点。若再次换 rank，另存映射版本，并同时核验源/目的物理设备、数据和实际行数；改变 seed 到物理源的绑定或交换了源卡的实验不能作为“只换接收 rank”的因果对照。

## 3. 执行顺序与最小矩阵

所有独立实验串行，一个逻辑 run 只有一个设备提交者。断连先查已有收据及进程归属，不重复提交；新 run 使用新 ID，保留失败收据。每阶段完成退出码和资源释放检查后才进入下一阶段。

| 阶段 | 最小执行内容 | 可回答的问题 / 进入下一阶段的条件 |
|---|---|---|
| P0：身份与能力 | 核验 8 节点×8卡、现有作业、四接收节点和共同源的物理映射；冻结算法与实际 worker 加载身份；核实计数器和独立微基准的可用性 | 错位、缺卡、混库先修身份；没有单 peer 能力则对应阶段 NOT_RUN，不能伪装成已完成 |
| P1：完整精度 | 使用所选算法已有精度入口，全部 64 rank 的 8 类输出逐 bit；同 SymmBuffer 三个输入逆序反向；Timer 开关精度检查 | `64×8=512/512`，不是 32 owner×8；任一差异保留首差异并停止性能结论 |
| P2：单路径无 GEMM | 固定共同源 S，四接收节点各卡 0/4，分别读 S 卡 0 和卡 4；共 16 个有向路径单元，每次只激活一个路径 | 某接收端/源卡组是否在孤立读取时已慢；验证每次完成后数据与字节数 |
| P3：最小机内对照 | 仅对 P2 复现的一组“疑似接收节点＋对照接收节点”，分别测机内卡 `0←4` 和 `4←0`；无 GEMM，其余消息相同 | 区分接收设备/机内通路异常与只在机间出现的差异；机内路径拓扑不同，正常不证明远端路径正常 |
| P4：原通信并发、无 GEMM | 选 P2 中一个慢单元及匹配快单元，恢复原记录的 peer、owner 和逐请求行分配/并发；复用独立通信微基准 | 单 peer 正常而原并发变慢，支持并发争用；必须核对源端实际提供字节，不以预期均衡代替 |
| P5：相同并发＋GEMM | 在 P4 完全相同通信请求上，仅增加接收端匹配 GEMM 工作；必要时再独立增加源端 GEMM，不能两边同时改 | GEMM 加入是否扩大差异；归为接收/源端资源争用线索，不能仅凭时长命名具体端口故障 |
| P6：原完整 kernel | 恢复所选原算法，采正式 perf 与独立 timer；完整前反向/Event、全部64rank原始数据；关联最后 Dispatch、Combine、末屏障 | 判断已复现物理路径差异是否解释完整前向关键路径与尾部，而非仅局部累计时间 |

P2 的 16 个单元按以下顺序安排，减少节点和时间漂移的混淆：固定接收卡 `d=0`、源卡 `s=0`，先做 `C22→T25→T25→C22`，再做 `C27→T26→T26→C27`；随后按同顺序覆盖 `(d,s)=(0,4),(4,0),(4,4)`。箭头表示串行测量次序，不是数据流；数据流始终是共同源 `S[s]` 被目标接收卡 `d` 读取。每个单元采用同一预热、样本数和完成边界，收据保存全部原始值和实际顺序。

这里的 C/T 只是物理位置对照，源码和 wheel 完全相同。首轮用执行者既有微基准的固定采样设置，执行前写入收据；不得把完整 kernel 的 warmup2/loops12 冒称已证实适合微秒级微基准。若 16 行批太短而需多批重复，固定每次调用内的批数、批间同步和总字节，报告“单批延迟”与“多批吞吐”各自边界，不用总时间简单相除冒充单批延迟。差异接近噪声时，仅重复对应成对单元并反转次序，不扩大为全网扫描。

P4 的“原并发”必须从本次完整 kernel 的实际 peer/owner/行列表和并发证据得到。不能拿任意 all-to-all 压力当原并发；若既有微基准只能近似重放，记录偏差并称“并发模拟”，结果仅支持该模拟。P5 若无法保持相同通信请求，不能把它与 P4 的差异单独归因 GEMM。

### 源端实际字节为何必须记录

对于 remote read，源节点在给其他节点供数。接收方读到同样行数，不代表各物理源卡或源端口承受相同总流量。将每条完成请求按物理源聚合：`requested_src_bytes = Σ 完成请求的真实 request_bytes`，同时统计重复行、不同接收端数、并发读者数和实际完成字节。若有窗口端口字节增量，单列其与请求字节的差异及后台流量；不能默认一一相等。

只有 peer 数相同、实际源端请求量和并发窗口也匹配，P4/P5 的快慢才是可比对照。如果慢的一侧恰好向同一源卡集中更多请求，先归为流量分配/源端热点，不能直接归为接收 `.25/.26` 的硬件问题。balanced 路由不自动保证每个时间窗口的物理源端流量均衡。

## 4. 按结果扩展，避免穷举

1. **P2 同一物理源卡稳定复现差异**：先在同一源节点补测相关组的另外一张卡（例如卡1或5），确认不是单个源设备。若同组一致，再补齐该组；不要先测试所有源节点。必要时更换第二个共同源节点重复同一小矩阵，区分源端与目的端相关性。
2. **P2 正常，P4 才慢**：固定同一慢/快接收对，逐层复用“单 peer→该原源卡组→原完整 peer 集合”的既有微基准模式。每一级记录实际请求和重叠窗口，只扩大到能复现的最小并发集合。
3. **P4 正常，P5 才慢**：先单独增加接收端 GEMM；只有源端供数字节/读者压力提示时才测试源端 GEMM。不得同时改通信批量、读取顺序、GEMM形状和源端负载。
4. **机内也慢**：优先检查该接收设备、内存/计算争用与机内路径；仍须用端口和映射证据才能排除或定位机间部分。若机内正常，只能缩小范围，不能直接证明机间网络故障。
5. **只在完整 kernel 复现**：保留为调度/通信/计算交互待定；不得把未复现的微基准强写成网络定因。结合末屏障关联继续审核，另行提出最小必要补采。

## 5. 独立微基准的最小接口与能力门

已核实的仓内 `run_p1_ep64.sh` 只提供 `build` 和完整 `run NODE_RANK LOCAL_IPV4`，没有已确认的 single-peer、GEMM-off 或物理端口过滤参数。本文不编造这些选项，也不把训练入口改成微基准。P2–P5 由唯一执行者复用已有独立微基准，并在运行前给出真实入口/版本/命令；如必须适配，其实现和设备验证属于执行任务，本文不创建程序。

| 接口 | 必须可配置或可核验的最小语义 |
|---|---|
| 端点选择 | 以已冻结的物理源/目的设备对为准；记录逻辑rank、真实NPU ID、卡位、稳定设备标识，拒绝静默重映射 |
| 传输与工作量 | 前向同类 MTE remote read；7392 B有效载荷/行、原实际wire长度、16行批；地址/对齐/步长/行列表、请求数量和原完成语义可追溯 |
| 并发选择 | 一个活跃 peer；或记录的原 peer/owner 并发；必须输出实际活跃集合和每源实际完成字节，不能只有请求配置 |
| GEMM控制 | 无 GEMM / 仅接收端 GEMM / 仅源端 GEMM 三种独立状态；给出 GEMM 形状、数据精度、原始时段和与读取的真实重叠 |
| 原始结果 | 每次请求或测量批的开始/完成、计时域、行/字节数、返回数据检查、预热/样本标签、错误与退出码 |
| 运行边界 | 唯一 run ID、现有作业归属、预检、超时和退出资源收据；复用已有执行工具，不增加另一个设备提交控制器 |

缺少真实完成时刻时只能报告该工具的 scope 延迟，不能称纯链路传输耗时或有效带宽。不能用 barrier 的返回替代某条请求的完成时间。无法满足物理映射、字节/内容检查、匹配传输方式的工具不进入物理单路径结论。

## 6. 窗口计数器与时钟

端口计数器目前的可用性 **UNKNOWN**。由执行者使用现场已确认工具读取，不在本文猜测硬件 CLI、管理端口或权限。先记录读数单位、方向、位宽/回绕、累积或瞬时语义、设备与端口映射，之后在同一 run 的预热后、采样前及采样后读取；慢/快位置采用同样窗口。不要重置共享计数器来取差值。

希望采集的字段是端口 TX/RX 字节与包、可用带宽/速率、重传/重试、PFC或等价流控暂停、ECN/拥塞标记、丢弃、队列/信用等待、CRC/FEC及链路状态。现场不支持的字段逐项记 `UNAVAILABLE`，未核实记 `UNKNOWN`；缺计数器不阻止可执行的单路径时长对照，但结论只能止于“该物理端点组合相关”，不能命名某根线缆、交换机或端口故障。

每条计数器记录保存 `run_id, source_tool/version, device_id, port_id, direction, counter_name, unit, value_before/after, read_time_before/after, delta, reset_or_wrap, background_activity, artifact_ref`。只在映射、窗口、读数语义都匹配时关联慢路径。Health OK、累计 CRC/FEC=0 不能替代这些窗口增量。

Timer 的各 rank 原点和计时域不能直接拼接。优先在每 rank 内使用同一设备时钟，核验同rank跨lane是否同域；保存频率/周期到时间换算。跨 rank 若使用现场已有校准能力，保存共同标记、设备与主机时钟映射、offset、漂移、校准残差/误差上界、校准前后时间；误差范围不小于待解释差异时，跨rank先后结论仍为 UNKNOWN。只同步主机 NTP 或按 kernel 开始把图左对齐不构成设备时钟校准。

没有校准时仍可比较各rank局部耗时、同一 iteration 的最慢rank、屏障等待长短和重复出现的相关性；不得声称某rank的 Combine 绝对完成时刻晚于另一rank，或将不同rank区间取并集计算全局关键路径。

## 7. 全部 64 rank 精度与完整 kernel 尾部

精度字段为 `y, dx, dtopk_weights(dP), dw1, dw2, shared_dw1, shared_dw2, counts`；rank 0–63各出现一次，单次对照共512项。复用已核验、身份与配置完全一致的有效证据，否则用现有精度入口补齐。另留三输入逆序反向 `[2,1,0]` 的输出哈希和通过状态；Timer采集的64rank `timer_exact` 全为true。32是owner数，不是精度rank数。`run_p1_ep64.sh run` 跳过precision，其 `passed=true` 不替代本门。

正式性能使用所选同一算法的 perf 产物，固定 warmup2/loops12；历史原启动器 loops8 样本不混入本轮。Timer独立采集，保存64rank原始bin，聚焦物理 `.25/.26/.22/.27` 卡0/4对应rank，并检查其余rank是否成为新的最慢者。P1完整精度及资源检查通过后，执行者可复用已确认的仓内入口；以下只是已有命令的模板，环境变量必须由执行者按冻结收据填写：

```bash
export P1_UDMA_MASK=12
export P1_TRACE_RANKS=0-63
bash "$DEEPEP_REPO/experiments/megamoe/scripts/run_p1_ep64.sh" \
    run "$NODE_RANK" "$LOCAL_IPV4"
```

`P1_SHARED_DIR` 必须指向已选版本匹配的wheel根，八节点共用新 `P1_RUN_ID` 和通信参数。原基线 `7d0dbf56` 的源码目录与wheel目录必须对应；不能在PR24 checkout上加载旧库。本方案不重新发布wheel、不另建worker、不并跑64卡任务。已核实可用的健康查询为 `npu-smi info`；更详细的端口命令待执行者确认。

每个 rank/owner/wave 从原始事件记录中列出最后 Dispatch `D_end`、最后 Combine `C_end`、`D_end` 后实际观测到的 Combine 条数/rows/区间累计与并集、观测尾跨度 `max(0,C_end-D_end)`，以及末 `AIV_FINAL_CROSS_RANK_WAIT` 入口/出口/时长、Unpermute 和 `KERNEL_TIMING`。跨界 Combine 条目单列，不能按时长比例推行数。首先检查 header、容量和事件完整性，区别原span与扣除已记录wait的视图。

用同一 `iteration_id` 关联物理路径分类与完整kernel尾部：慢物理端点是否持续出现较晚的本rank Dispatch供给、Combine尾和较长kernel；其他较快rank是否主要在末屏障等待。长屏障可能是等待别的rank，不能因此把该等待rank判为慢接收节点。未校准时只报告这些局部耗时与重复关联，不声明跨rank绝对因果顺序。

现有detail OFF Timer无法精确量出最终 `send(true)` 入口、全部等待或精确剩余组数，也不含逐peer完成和链路利用率。末屏障尾不等于本rank Combine耗时；局部 Dispatch累计、各lane最大值和各阶段累计不能相加成关键路径。若物理慢路径改善而完整kernel/屏障尾不变，结论是该路径未被证明是当前完整性能瓶颈。

每次调用取 `F_i=max_r F_ri`、`B_i=max_r B_ri`、`P_i=max_r(F_ri+B_ri)`，报告原始序列和argmax物理端点。P50/P95沿用本轮 `CAB9_ACCEPTANCE.md` 的线性插值：将n个样本升序排列为x，令 `h=(n-1)p`、`j=floor(h)`，计算 `x[j]+(h-j)×(x[min(j+1,n-1)]-x[j])`；p分别为0.5/0.95，并报告n。基线补充节出现的nearest-rank文字不混入同一统计。Event单独报告实际边界和microbatch单位。物理诊断筛查不能宣称完成PR24两轮ABBA、90%MFU、整模型或训练质量验收。

## 8. 收据与结果分类

一个阶段收据至少包含以下记录，不要求新控制器或新文件格式；可在现有run收据中增加字段，原始报告不覆盖：

| 记录 | 最小内容 |
|---|---|
| `identity` | 第2节完整拓扑、选定算法、实际worker加载SO、依赖、构建/Timer配置、输入和实际tiling |
| `plan` | 唯一提交者、已授权执行任务引用、矩阵单元、运行顺序、采样设置、唯一run ID、复用证据及适用范围 |
| `path_samples` | 物理src/dst、iteration、活跃peer/owner、GEMM状态、实际rows/payload/request/completed bytes、时钟域、原始开始/结束/时长、返回数据检查 |
| `counter_samples` | 第6节字段及窗口原始输出；可用性逐项声明 |
| `full_kernel` | 64rank精度512项、逆序microbatch、timer_exact、F/B/P/Event原始样本、最后Dispatch/Combine/末屏障及物理映射 |
| `exit` | 全部节点退出码、失败首证据、残留进程/占用与释放检查、未完成项、原提交收据及恢复入口 |

结果只能按证据落入以下类别，必要时多个并存：

| 分类 | 最低证据 | 不能越界的结论 |
|---|---|---|
| `ISOLATED_PATH_SLOW` | P2同物理源、相同实际字节和完成边界，重复慢/快对照稳定分离 | 仅定位端点组合；无端口证据不能认定线缆或交换机故障 |
| `CONCURRENCY_DEPENDENT` | P2可比且正常，P4相同单元在原并发下稳定变慢；源端实际字节/读者数可核验 | 区分流量集中与拥塞待计数器；不因CRC/FEC为0排除 |
| `COMPUTE_CONTENTION_DEPENDENT` | P4与P5通信相同，仅匹配GEMM状态改变且真实重叠已证实 | 只归因已隔离的计算/存储争用条件，不自动定位HBM或端口 |
| `FULL_KERNEL_TAIL_ASSOCIATED` | 上述机制复现且完整kernel同轮次、同物理端点的供给/尾部/最慢rank关联稳定 | 无时钟校准不能声称跨rank绝对因果；不能仅靠图上空白认定 |
| `NO_REPRODUCTION` | 身份、工作量、完整采样均有效但本轮没有复现 | 不推翻截图，也不等于全网健康证明 |
| `INCONCLUSIVE` | 噪声不可分、源端工作不匹配、微基准近似、映射/时钟/事件证据不足 | 明确缺什么；不强行PASS/FAIL |
| `INVALID` / `NOT_RUN` | 混库、缺rank、数值差异、无效退出等 / 对应阶段尚未执行 | 无效样本留档但不进入性能结论 |

本轮交付应给出每一阶段实际状态、最小复现单元、可确认与不能确认的归因、全部工件目录，以及原运行收据的恢复入口。设备组件、完整算子正确性、正式性能、整模型和训练质量分别列状态；目前均未由本文执行。

## 9. 来源与恢复入口

- [柜9/柜11基线复现](C:/prof/megamoe_mxfp8/1206_ep64/P1-W8A8-EP64-柜9柜11基线复现.md)：固定算法、参数、历史拓扑、已确认入口。
- [CAB9_ACCEPTANCE.md](C:/Users/amengjia/Documents/Codex/moonep/outputs/ep64-cab9-wave-diagnosis-20261206/CAB9_ACCEPTANCE.md)：64rank逐bit、统计口径和Timer观测边界。
- [PR24使用说明](ep64_dispatch_pair_usage.md)：已有精度/完整运行入口及加载身份要求；本轮只选pair0。
- [量化布局](../csrc/kernels/mega_moe/stage/mega_moe_token_quant.hpp)与[Dispatch读取](../csrc/kernels/mega_moe/stage/mega_moe_token_dispatch.hpp)：7392有效载荷与实际wire长度的区别。
- [完整轮转与末屏障](../csrc/kernels/mega_moe/mega_moe_wave_a8w8.hpp)、[仓内运行入口](../scripts/run_p1_ep64.sh)：保持原kernel、D16/C2与现有入口的能力边界。

后续从P0已有收据恢复，先确认唯一执行任务和原run是否仍在运行，再补最早缺失的阶段。本文不转移设备提交权，也不授权本审核聊天启动实验。
