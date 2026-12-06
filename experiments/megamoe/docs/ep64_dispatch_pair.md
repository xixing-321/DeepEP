# EP64 Dispatch 双轮转候选（默认关闭）

基线：`7d0dbf56dc0a7c6ae4aff9f9c83523035daf56a1`。本候选只调整前向
`DispatchAndSendReadyRows` 中非阻塞 Combine 的服务位置，未启动设备验证。

构建开关、64-rank逐bit对照、计时与原始trace导出命令见[PR24使用说明](ep64_dispatch_pair_usage.md)。

后续离线整网 trace 分析与柜9物理路径对照见[下一轮执行与核验入口](ep64_validation_next_round.md)。两套系统的证据分开，设备仍由另一执行任务提交。

## 机制与适用范围

保持每次 Dispatch 最多16行、每次 `send(false)` 最多2个M256行组：

```text
原版：D16 C2 D16 C2 D16 C2 D8 C2
候选：D16 D16 C2 C2 D16 D8 C2 C2
```

这里C2是最多服务2组，不保证就绪或实际发送2组。原调用位置产生一次服务机会，
每两次Dispatch或wave结束时兑现；检查欠账，消费机会后即丢弃，不重试未就绪请求。
首wave/尾wave不补造机会。最终`send(true)`、MTE/UB排空和完成屏障保持不变。
推迟调用会改变就绪采样时间，因此**保持的是服务上限与机会规则，不是保证实际
调用数、完成数或排队时延与原版相等**。

完整wave为1792行，每owner56行，7个回传行组。直接把C2降到C1，每wave只有最多4组
服务能力；本均衡输入下73次Dispatch最多产生70次非阻塞调用，128个行组至少58组
留到最终排空。这不是本候选采用的机制。

门控要求：训练保存routes、MXFP8输入、TopK权重预取、非量化Combine，EP64、M4096、
H7168、F2560、TopK8、每卡8路由专家、共享MX分支、mask12、scratchWaveSlots=0、
7个M256组/wave、32个owner、maxOutputSize32768。其他配置走原调用顺序。
不改变peer/owner映射、目标地址、量化值、K/TopK归约顺序、反向或公共Python调用接口。

## 构建与路径确认

沿用基线依赖与构建命令，仅候选额外设置：

```bash
export DEEPEP_MEGAMOE_W8A8_DISPATCH_PAIR=1
```

默认值0，合法值0/1，构建配置包含该选项以隔离缓存。CMake显式传入普通设备镜像及
存在时的tuned镜像；EP64无需、也不会仅因该选项而改走旧EP8 tuned入口。
原生扩展属性`w8a8_dispatch_pair`仅证明构建选项，不能单独证明调用命中门控。
后续验证必须同时核对实际加载SO、运行tiling和trace里的连续Dispatch片段。
Timer/detail版本必须独立构建；其时间不得替代关闭打点的性能成绩。

## 新证据的解释及反例

本地柜9原始trace复算（ms）：

|rank/group|Dispatch累计|期间Combine|首次至末次Dispatch|
|---|---:|---:|---:|
|36/7|5.486085|1.432936|7.005818|
|36/24|2.705417|0.497980|3.264703|

在均衡输入、ranksPerNode=8和冻结版本peer/owner公式下，两组各搬1024行，其中
跨机行964/640。因此机内比例解释部分差异，不能将全部差值认作调度可回收时间。
同一公式下group6/26跨机行1004/996，Dispatch却为5.694811/3.937867ms：
**跨机行数接近不代表通信成本接近**。peer分布、消息切分、地址局部性、链路、
并发竞争、HBM/MTE争用和提交能力仍可能不同。Dispatch区间也包含这些路径上的等待。

排除`group % 4 == 0`的较多机内流量组，本地复算前半/后半owner Dispatch中位数：

|rank|group0–15（ms）|group16–31（ms）|比值|
|---|---:|---:|---:|
|36|5.454373|3.943344|约1.383|
|44|5.429752|3.989378|约1.361|

用户补充“其他八张采样卡比值为0.92–1.07”；此范围记为外部提供分析，本候选未取得并
独立复算全部八张图。该对照削弱“代码必然使所有rank前半owner都慢”的强假设，也不
能排除“同一方案与特定路径/启动相位交互”的假设。现有覆盖不足以指认固定物理卡，
更不能推定故障卡。rank到物理设备、原启动器实际ranksPerNode仍需运行收据确认。

先前wave5/7/9分析已将rank36/44的103个>30μs空档与对应输入tile最后Dispatch
贡献结束后的2μs内恢复关联；这是强时间/源码关联，不是直接记录了每个flag地址。
当前共享分支slots=0，排除了循环scratchReleased作为这些中段等待的直接原因。

两次Combine连续执行可能造成更长局部停顿；减少前段空泡也可能增加最后发送拖尾。
因此本候选仅检验轮转调度的贡献，不宣称解决全部Dispatch差异或达到90%MFU。

## 验证与恢复边界

主机测试：

```bash
python -m pytest -q experiments/megamoe/tests/w8a8/test_dispatch_pair.py
python -m pytest -q tests/runtime/test_build.py -k w8a8
```

调度测试提取生产源码的门控及整个Dispatch外循环，编译后用确定性通信模拟器执行。
验证关闭时与冻结原顺序一致，首/尾wave、空专家、尾块和跨专家范围，各owner行覆盖
恰好一次，生产范围与偏移不变，即时/延迟/最终才ready、无欠账和最终排空。
模拟器不证明真实peer DMA、可见性、Ascend编译或逐bit。需要C++17编译器，可用CXX指定。

后续恢复设备实验前须单独明确授权。先做64rank八类输出逐bit，再做独立Timer诊断与
无打点重复对照；观察ready、AIC等待、最后Dispatch、最后Combine、屏障及完整kernel
最慢rank P50/P95。前段等待减少但尾部抵消收益则淘汰；反向不得回退。原始样本、
编译选项、SO身份及退出释放均需归档。native/device/性能/整模型/训练质量：NOT_RUN。
