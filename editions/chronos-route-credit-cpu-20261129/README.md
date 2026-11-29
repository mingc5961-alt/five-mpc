# Chronos 路线记忆、波束保持期与同费调度实验

这是 2026 年 11 月 29 日在 48 核 CPU 上完成的冻结实验。研究对象是稀疏定位时，从既有航线和本机历史中估计 Chronos 原生波束的可用时长，并据此分配下一笔定位。正式实验使用 48 个独立底层种子，每个种子生成两种配对的 16 架机群。R16 的 16 架都有可复用路线，M8 的 8 架有可复用路线，另外 8 架飞随机航线。每场闭环持续 180 秒，共用 849 笔定位时刻，实际定位占时 2.6319 秒。

## 按目的找文件

| 路径 | 内容与用法 |
|---|---|
| [report/](report/) | 最终两张 PDF 图、E2 的 14 种方法主表、逐世界效果、配对区间、参与率、校准、消融和吞吐风险表。读结果从这里开始。 |
| [models/](models/) | 本轮冻结的寿命概率模型、候选融合和告警参数、前缀投影、8 个完整 VALUE 模型及 8 个粗特征对照。大权重在下表所列附件中。 |
| [src/](src/) 与 [run_cpu.py](run_cpu.py) | 实际运行的代码。scenes、flight_motion 和 bank 生成轨迹，signals、panels 和 heads 实现检索与预测，service 和 confirmation 运行逐预约无线闭环，experiment_stats 和 extra_results 生成最终报告。 |
| [handoff/](handoff/) 与 [系统模型与实验计划](系统模型与实验计划.md) | 研究协议、36 个实验条目、模块设计、输入规范和逐微秒的 849 笔定位表。 |
| [freeze.json](freeze.json) 与 [manifest.json](manifest.json) | 冻结的世界、工作点和模型哈希，以及原始底座、微调权重、误差管、软件版本和运行环境。原始绝对路径用于识别服务器输入。 |
| [receipts/](receipts/) 与 [smoke_acceptance.json](smoke_acceptance.json) | 原生模型回归、无线账本、生产验收、实验完成数和最终报告摘要。文件名含 1625 的 CSV 是 43 对种子的阶段分析，最终结果使用 report。 |
| [queue/](queue/) 与 [diagnostics/](diagnostics/) | 逐任务最终状态、种子与目录映射，以及相同付费状态下对两种选人策略的短窗诊断。 |
| [logs/](logs/) 与 [runtime_estimate.md](runtime_estimate.md) | 资源采样、各阶段日志及开跑时的估计。资源 CSV 截止最终报告取哈希时，逐场实耗见 report/episode-resources.csv。 |
| [analysis/](analysis/) | 对已有回执做 16:25 阶段分析及寿命概率核算的辅助脚本，保留当时使用的路径。 |
| [archives/](archives/) 与 [版本附件](https://github.com/mingc5961-alt/five-mpc/releases/tag/chronos-route-credit-cpu-20261129) | 大文件分包索引、逐文件清单、大小及 SHA-256。按需下载源码以外的原始数据和权重。 |
| [provenance/](provenance/) | 原始交接包、Chronos-2 上游模型卡、许可证和实验环境的 Python 包版本。 |

## 下载哪些附件

| Release 附件前缀 | 解压内容 |
|---|---|
| chronos2-base | Amazon Chronos-2 原始 model.safetensors 和 config.json，上游快照为 29ec3766d36d6f73f0696f85560a422f50e8498c。 |
| chronos2-finetuned-native-tube | 实际加载的 seed 7 微调 best.pt、原生误差管 bundle.pkl、训练曲线及离线校准记录。 |
| frozen-heads-and-baselines | 本轮 19 个冻结件、沿用的 E1 校准模型，以及 17、29、41 三个种子的 AoI-DQN 对照权重。 |
| runtime-and-reference | 数值与无线仿真依赖、Chronos 微调源码和世界 1400 回归输入。 |
| bank-index、bank-flights | 三档嵌套库索引、三组抽样，以及全部 16,384 条外部航迹。 |
| prefixes、panels、scores | 新世界的付费观测与原生预测、离线真值、外库和本机证据回放、逐查询评分与决策明细。 |
| labels | 训练 VALUE 的 8,192 个候选短分支及对应状态。 |
| episodes | 开发、特征消融、生产验收、正式主实验和敏感性各场的 849 笔事件、无线账本与逐笔策略明细。 |
| native-prediction-cache、native-and-queue | 实际产生的原生预测缓存、一致性 SQLite 队列快照和世界 1400 的独立原生输出。 |

所有分包都从同一个工作区根开始解压。资产表给出每个附件的确切文件名。成员表列出附件内的相对路径、字节数和 SHA-256。[分包索引](archives/assets.json) · [逐文件清单](archives/members.tsv.gz) · [分包 SHA-256](archives/SHA256SUMS)

## 正式结果

E1 完成 96 个正式面板和 24 个受控面板。E2 完成 640 场开发、64 场特征消融、16 场生产验收、1,536 场正式主实验和 384 场敏感性实验，合计 2,640 场。目录中 31 个必跑项已结案，另 5 个条件扩展的状态见最终任务表。[最终任务表](queue/最终任务表.tsv) · [最终报告回执](receipts/report.json)

在主倍率 0.75、相同定位成本下，完整路线调度器相对同结构时间近邻调度器的配对结果如下。括号内为按 48 对独立种子计算的 95% 区间。[正式配对结果](report/paired-contrasts.csv)

| 机群 | 净吞吐差（Mbps） | 整场风险差（百分点） |
|---|---:|---:|
| R16 | +7.81（+4.73 至 +10.90） | +0.032（−0.063 至 +0.127） |
| M8 | +25.18（+18.78 至 +32.01） | −0.053（−0.185 至 +0.074） |

E1 同向复访主层中，完整空间方案相对时间近邻平均少误放约 0.023 秒，同时分别多错过 0.216 和 0.240 秒可安全使用的时间。主实验固定同一已购历史下的 Chronos 指向与原生误差管。两种机群中各策略的绝对水平见 E2 主表。空间告警在正式签发记录中的采纳数为零，warning-matched.csv 是无数据行的原始输出。[E2 主表](report/E2-14-methods.csv) · [E1 逐世界结果](report/E1-worlds.csv)

## 恢复与核验

在有 git、GNU tar、zstd、sha256sum 和 GitHub CLI 的 Linux 上，以下命令从仓库根运行。把下载和解压目录设在独立空目录。本版本保存了原实验源文件和原件哈希。

```bash
tag=chronos-route-credit-cpu-20261129
edition="$PWD/editions/$tag"
archive_dir="$PWD/chronos-release-assets"
restore_dir="$PWD/chronos-restored"
mkdir -p "$archive_dir" "$restore_dir/chronos_dual"
gh release download "$tag" --repo mingc5961-alt/five-mpc --pattern '*.tar.zst' --dir "$archive_dir"
(cd "$archive_dir" && sha256sum -c "$edition/archives/SHA256SUMS")
cp -a "$edition/." "$restore_dir/chronos_dual/"
git clone --filter=blob:none --sparse https://github.com/mingc5961-alt/five-mpc.git "$restore_dir/chronos_dual/release"
git -C "$restore_dir/chronos_dual/release" sparse-checkout set editions/chronos-route-849-20261128 editions/g1-icc-server-20261128/source editions/g1-icc-server-20261128/results/paired_linux_v2/learning/formal
git -C "$restore_dir/chronos_dual/release" checkout --detach 3697cf3a0c895611547626e2346db113282ebdb5
for part in "$archive_dir"/*.tar.zst; do tar --zstd -xf "$part" -C "$restore_dir"; done
(cd "$restore_dir/chronos_dual/report" && python3 -c 'import json,hashlib,pathlib; d=json.load(open("../receipts/report.json")); assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in d["files"].items()); print(len(d["files"]), "report files verified")')
```

结果表的核验仅需 Python 标准库。完整物理重跑使用原服务器目录布局（/data/chen）和已记录的软件环境。旧实验代码引用固定路径；换机时可把恢复目录挂载到 /data/chen。旧版源代码工作树位于 chronos_dual/release，需检出 3697cf3a0c895611547626e2346db113282ebdb5，并保有其运行时提交 17e8144df322ef6f54cd52d399fb6a3460881535。建议先在空位置检出旧工作树，再恢复分包中的旧基线文件。源码与环境、原生回归及分阶段执行入口见运行说明。[运行命令](RUN_COMMANDS.md) · [Python 版本依赖](provenance/requirements.txt) · [旧版代码](https://github.com/mingc5961-alt/five-mpc/tree/3697cf3a0c895611547626e2346db113282ebdb5)
