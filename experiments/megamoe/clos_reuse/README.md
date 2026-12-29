# EP16 / EP32 跨板 CLOS 建链实验

[方案说明](../docs/clos-channel-reuse.md)用 R0 写 R8 的例子解释了为什么要分开选本地队列和远端目标。这里给出基于本分支 SHMEM `89b76a21` 的 Host 实验实现。默认构建不加载本目录的文件，SDK 的公开接口、设备端和算子分核均保持原样。

## 从哪里看实现

- [manager.patch](manager.patch) 修改 SHMEM 的 `device_udma_transport_manager.cpp` 和同名头文件。在已有端点交换中校验所有 rank 的模式与拓扑。在 `BuildDirectChannels` 过滤真实组合，在 `ReadChannelContexts` 完成后、发布设备表前调用 `Prepare`。原有代码仍只等待和销毁真实句柄。
- [clos_reuse.h](clos_reuse.h) 实现配对和补表。`Compatible` 区分本地直连与跨板双平面。`Keep` 定义真实来源，`TargetQp` 选同一目标的可用记录。补表时先复制本地 SQ/CQ，再覆盖 SQ 里的远端 TP ID、EID 和对应的注册内存。已补记录不作为后续来源。
- [test_clos_reuse.cpp](test_clos_reuse.cpp) 直接调用上述 C++ 实现。用另一套独立掩码构造输入，逐 rank 检查对称性、完整性、队列与目标字段、错误拓扑、缺失来源和重复窄面 QP 的队列身份。

仅适用于每板连续 8 个 rank、EP16 或 EP32、32 个 token QP、direct UDMA、共享 Jetty、端口加权和 6+2 双平面。不要设置公开的稀疏掩码、多链路策略或自定义网络层。单板强制 CLOS 的 EP8 实验来自另一版 SDK，不在本移植中。

## 先在 CPU 上复核

以下命令均在 DeepEP 仓库根目录执行。第一组仅需 Python 3 和 C++17 编译器。

```bash
EXP=experiments/megamoe/clos_reuse
WORK=$(mktemp -d)
python3 -B experiments/megamoe/tests/verify_clos_qp_plan.py
g++ -std=c++17 -O2 -Wall -Wextra -Werror -UNDEBUG \
  "$EXP/test_clos_reuse.cpp" -o "$WORK/test-clos"
"$WORK/test-clos"
```

## 导出到新目录

准备一个本地 SHMEM Git 仓库，其中包含 [dependencies.lock.json](../../../dependencies.lock.json) 指定的提交。使用 Python 3.12、setuptools 和 Git。`SHMEM_GIT` 缺省使用已初始化的子模块。输出目录必须在两个源码树之外且尚不存在。

```bash
SHMEM_GIT=${SHMEM_GIT:-"$PWD/third-party/shmem"}
python3 -B "$EXP/stage.py" --source "$SHMEM_GIT" --output "$WORK/source"
```

[stage.py](stage.py) 从 Git 对象导出锁定源码，校验并应用本分支的[发行补丁](../../../third-party/patches/shmem-udma-port-weighted-qps.patch)，再应用 `manager.patch` 和复制 `clos_reuse.h`。导出目录的 `clos-reuse.json` 记录版本和各项 SHA-256。源仓库工作区、本地改动和原有安装目录不受影响。只应用 `manager.patch` 会缺少头文件。普通构建脚本先处理本地改动再应用发行补丁，顺序与本实验不同。

本地已配置 CANN 开发头文件时，可以把 CPU 回归切换到 SHMEM 真实的 `SqContext`、`CqContext` 和 `RegedBufferEntity` 类型。测试中的队列和内存内容仍由 CPU 构造。

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -UNDEBUG -DDEEPEP_CLOS_REAL_CONTEXT \
  -isystem "$WORK/source/src/host/utils/under_api" -isystem "$WORK/source/include" \
  -isystem "$ASCEND_HOME_PATH/include" "$EXP/test_clos_reuse.cpp" -o "$WORK/test-types"
"$WORK/test-types"
```

## 单独构建实验 SDK

在与分支匹配的 Linux / CANN 构建环境中准备 nlohmann/json 3.11.3 的单文件头，将 `JSON_HPP` 设为其路径。构建使用另一个全新目录。

```bash
python3 -B "$EXP/stage.py" --source "$SHMEM_GIT" --output "$WORK/build-source" \
  --build-sdk --json-header "$JSON_HPP"
export SHMEM_ROOT="$WORK/build-source/install/shmem"
python3 -B scripts/record_shmem_sdk.py --sdk "$SHMEM_ROOT" --check --require-release-patch
```

沿用[仓库构建指南](../../../docs/build.md)的外部 SDK 方式重建 W8A8 wheel，避免再次重建默认 SHMEM。核对 SDK 的 `deepep-sdk.json` 和 wheel 的构建记录，确认 `source_patches` 同时包含 `deepep-release`、`clos-reuse-manager`、`clos-reuse-header`，并确认实际加载的库匹配。仅修改标准 wheel 的环境变量不会获得本功能。

## 设备验证次序

实验库在 OpenDevice 时读取 `ACLSHMEM_CLOS_REUSE`。每次切换模式都要重新初始化整个通信组，所有 rank 使用相同的库和设置。

| 设置 | 行为 | EP16 每卡实建 / 补入 | EP32 每卡实建 / 补入 |
| --- | --- | ---: | ---: |
| 未设置或 `off` | 沿用已有配置 | 全量时 480 / 0 | 全量时 992 / 0 |
| `check` | 全量建链，逐项比对，保留原表 | 480 / 0 | 992 / 0 |
| `compose` | 只建立选中组合，随后补齐表 | 256 / 224 | 272 / 720 |

先使用 `check`，在每个 rank 的 INFO 日志查找 `CLOS reuse rank=`。要确认 `local_diff` 和 `target_diff` 均为 0。差异只会报告，程序成功退出不能代替检查。`compose` 没有完整对照表，其零计数也不能用于证明等价。

确认 HCOMM 支持相应的跨 Channel 复用后，再单独验证 `compose` 的逐组合 PUT/GET、按 QP 等待完成、训练输出和吞吐。两种实验模式均要求 224 条直连 SQ 和 32 条跨板 SQ。若发现队列身份或覆盖不符，停止实验并将整组恢复为 `off`。当前原型不提供在线切换、自动回退、重连或重注册后的等价性保证。
