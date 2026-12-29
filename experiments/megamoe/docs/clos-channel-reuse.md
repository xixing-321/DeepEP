# MegaMoE W8A8 跨板 CLOS 建链方案讨论

对于四板 EP32，能否让同一个 worker 继续访问全部 31 个对端，同时少创建 720 条 Channel？

下面给出一份可在 CPU 上枚举的建链计划。它保留同板 Mesh，只在跨板 CLOS 上尝试分开复用本地队列和远端目标。本文讨论每板 8 个连续 rank、32 个 token QP、direct UDMA 和 6+2 双平面。[独立 Host 实验](../clos_reuse/README.md)提供了[真实建链筛选](../clos_reuse/manager.patch)和[表项组合实现](../clos_reuse/clos_reuse.h)。默认构建不加载实验代码，依赖锁和算子保持原样。

## 从 R0 写 R8 的一笔 PUT 看问题

R0 上负责 Q5 的 worker 要向 R8 写回结果。设备查找 `(peer=8, qp=5)` 时需要两部分资源。

- 本地提交需要 R0 的 SQ、CQ、门铃和队列进度。
- 目标访问需要 R8 的 TP、远端 EID、已注册内存区间及访问凭证。

全量建链为这个组合单独创建 Channel。若仅用稀疏掩码跳过它，算子就必须把工作交给其他能访问 R8 的 worker。另一种选择是在 SHMEM Host 发布设备表前，依据两个已有的真实上下文填好这个组合，保留原来的提交者。

| R0 上真实建立的记录 | 从这条记录取什么 | 取出的内容用在哪里 |
| --- | --- | --- |
| (R17, Q5) | 本地 SQ、CQ 和门铃 | 仍由 Q5 原有的提交者维护队列 |
| (R8, Q0) | 宽面 TP、R8 的 EID 和注册信息 | 按 R8 的实际地址和偏移访问 |

在资源确实可组合的前提下，数据仍从 R0 直达 R8。R17 不转发数据。补出的表项没有独立的 HCOMM 句柄，创建、等待和销毁仍只对真实句柄执行。PUT、GET 和按 QP 等待完成的接口保持原样。

## 为什么保留同板 Mesh

同板从 R0 到 R1、R2 用不同的本地直连 EID。即使用同一个 QP 编号，两个出口的 SQ 也可能不同。跨板 CLOS 在同一网络实例、同一平面上可以使用同一个本地出口。此时才有理由检查同号 QP 在多个对端之间是否共享了本地队列。

本分支 [Session 初始化](../../../csrc/runtime/session.cpp) 已能为 MegaMoE 配置 QP 数、共享 Jetty 和端口加权。[锁定依赖](../../../dependencies.lock.json) 为 SHMEM `89b76a21`。[端口加权补丁](../../../third-party/patches/shmem-udma-port-weighted-qps.patch) 的 `port_weighted_direct` 条件包含 `peer_qp_masks_.empty()`。只放开这项判断不会给缺失的组合生成有效上下文。建议保留公开掩码的既有语义，在运行时内部分开表示真实建链集合和设备可访问集合。

作为对照，[DeepEP-Ascend 的 Host](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/csrc/kernels/comm/hcomm.hpp#L435-L480) 在单域路径用同一组 Channel 覆盖本地队列和远端目标，[设备端](https://github.com/deepseek-ai/DeepEP-Ascend/blob/f5ea3045ba7f5c181b10f804f1eabd572db7b431/deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L300-L306) 分别按 AIV 和对端取信息。这里借鉴两个索引的用法，把组合提前到 Host。其单 CLOS 地址的数量公式不能直接套用到 Mesh 加双平面的场景。

## 每卡需要多少条 Channel

下面只数一个通信上下文中的非自身 token UDMA Channel。稀疏一行给出每对端限制为四条的对照规划，不代表本分支的默认设置。

| EP32 方案 | Mesh | CLOS | 实建 | 有效组合 | 每对端可用 QP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全量 | 224 | 768 | 992 | 992 | 32 |
| 每个对端只开放 4 条 | 28 | 96 | 124 | 124 | 4 |
| 保留 Mesh，跨板三宽一窄并补表 | 224 | 96 | 320 | 992 | 32 |
| 保留 Mesh，跨板一宽一窄并补表 | 224 | 48 | 272 | 992 | 32 |

对非自身对端计算 `d = rank ^ peer`、`board = d >> 3`、`slot = d & 7`。两端互换得到相同的 d。board 为 0 时保留全部 32 个 QP。跨板按下面的顺序验证。

1. **EP16 先保留三宽一窄。** 每个跨板对端从 `first = 4 * (slot ^ 2)` 开始建连续四条，远端目标从 `first + (qp & 3)` 取。每卡 224 + 32 = 256 条真实 Channel，补 224 项，最终 480 个有效组合。
2. **EP32 再试一宽一窄。** 每个跨板对端建宽面 `4 * slot + board - 1` 和窄面 `4 * slot + 3`。例如 R0 与 R9、R17、R25 分别建 Q4/Q7、Q5/Q7、Q6/Q7。宽面 Q4、Q5、Q6 各出现一次，三条 Q7 必须共用一套本地 SQ/CQ。每卡补 720 项。

EP32 的 48 条实链分为 24 宽和 24 窄。补表后每个对端的 Q0～Q31 中，`qp % 4 == 3` 的 8 个走窄面，其余 24 个走宽面。24∶8 描述的是可选队列号。实际字节分流还要测端口计数。

## 如何核对计划

在仓库根目录运行[离线检查](../tests/verify_clos_qp_plan.py)。脚本只使用 Python 标准库。

```bash
python3 -B experiments/megamoe/tests/verify_clos_qp_plan.py
python3 -B experiments/megamoe/tests/verify_clos_qp_plan.py --json
```

检查逐 rank 枚举，验证配对对称、Mesh 不变、所有本地 QP 均有来源、宽窄面匹配，以及有效组合数。来源只允许选自补表前的跨板实链。同号窄面有多个来源时按 rank 升序取第一份，实际运行时还必须验证这些来源确实是同一队列。

## 已知实验范围和待确认项

独立原型在 Ascend 950、CANN 9.2.1、[DeepEP ffa115bd](https://github.com/WanhaoZhang/DeepEP/tree/ffa115bdceaf753a4ca6a72dec213df78cc85011)、SHMEM `2c22f8a5` 的**单板 EP8 强制 CLOS**环境验证过。每卡实建 32 条后补齐 224 个组合，136,224 次读写中 116,768 次命中补表。W8A8 Pure 的同路由输出和梯度与全量对照一致。这一轮仍按 QP 除以 4 的余数区分三种宽面位置。

同一实验构建下，M2048、H7168、F2048、TopK6 的初始化从全量 33.75 秒降至 3.96 秒，每对端四条的对照为 3.49 秒。初始化从构造 SymmBuffer 计到设备同步，取最慢卡，三次启动取中位数。整步每次预热 10 步、测 50 步，每步取 8 卡最大值。六次未开启采集的前反向 Event 配对变化中位数为 −0.07%，独立采集的三次前反向主核均值变化中位数为 +0.51%。不能据此承诺运行期收益。

这些结果只归属原来的单板实验。本分支的移植基于 SHMEM `89b76a21` 和本仓的端口加权补丁，覆盖 EP16/EP32。另有 [C++ 回归](../clos_reuse/test_clos_reuse.cpp)和[独立源码导出入口](../clos_reuse/stage.py)。本次移植尚未做完整 SDK 编译、链接或设备验证。

建议在全量表完成只读比对后，请 SHMEM 和 HCOMM 维护者确认以下条件，再讨论默认运行时接入。

- 分别验证 SQ/CQ 标识、基址、深度、门铃及共享进度。保持每条物理 SQ 单一提交者，验证按队列等待完成的覆盖范围。
- RM 支持一对多仍需每个目标有效的 TP。对全量记录逐项只读比对 TP、EID、地址范围和凭证。特别检查 Q5 能否使用 Q0 的同平面目标。若不同宽面位置不能互换，重新评估 320 条的备选方案。
- 先查全量对照的本地和目标差异计数都为 0，再减少实建数。验证逐组合读写、负载偏斜、端口字节、重连和重注册后的旧表失效。配置不一致或来源不满足时，所有 rank 必须一致回退。
