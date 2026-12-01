# 复核和运行

**直接核对论文数值。** 在本版目录执行 `python -B verify.py`。仅需 Python 标准库。脚本核对归档 SHA-256，从 64 行仿真和 944 行实飞单位结果重新计算 32 行组均值，并核验每场 180 秒的账本。固定中心对照在同一骨干、同一世界或航次内配对。支持次数是全部付费起点上的计数；仿真时限误差按每机场景预设的 9 个登记起点评分，无线账本按全场付费起点执行。均值表中支持次数列表示每场或每航次的平均次数。

**从付费前缀运行。** 以下命令使用原 CPU 实验 Python 环境，包括 NumPy、pandas、SciPy 及参考包中关联代码的运行依赖。先在单独目录解压 `handoff/冻结输入与参考实现.zip`，在解压根执行 `python -B check_reference.py`，验证旧 802 笔回归及新版 7 秒边界。将本版的 `work/` 合并到同一个解压根的 `work/`。已有原服务器工程时也可将这两套源码放在独立实验副本中。使用旧版逐事件包时单独解压，避免旧脚本覆盖新版。

```sh
python -B work/unified_dual/check_feedback_7s.py
python -B work/feedback7_heads/run.py sim
python -B work/feedback7_heads/run.py field
```

后两条在工程根的 `outputs/新版反馈门控与40秒时限/` 写出逐单位结果和均值。固定中心四头分别计算，脚本校验缺证据时的逐笔回退、输入前缀及无线账本。7 秒规律档的外库候选数必须为零。配对区间的日期聚类复算使用本版 `field_intervals.py`。

**原始回放输入。** 发布包包括机构服务器使用的冻结参数、小规模参考世界、运行源码、结果和历史逐事件数据。全量从头推理还需要原 AMOVFLY 遥测、16,384 航次供体库、配套权重和中间缓存。实飞数据路径由 `AMOVFLY_LOCAL_DIR` 指向原数据目录。两套 Chronos 权重通过 `ROUTE_TRANSFER_BASE`、`ROUTE_TRANSFER_TUNED` 配置。原冻结件来源、哈希和旧版生成器由[代码导航](handoff/当前机制与代码导航.md)和[上一轮服务器数据归档](../chronos-route-credit-cpu-20261129/)索引。

| 实验 | 主要输入位置（相对实验工程） |
|---|---|
| 四头仿真 | `work/nov29_cagent/chronos_dual/prefixes/` 及配套真实轨迹、`work/unified_dual/sim_centers/` 内编号 24～27 的 R16/M8 两骨干冻结分支、`work/raw180/external_cache/`、供体坐标及索引、`work/life_factorial/` 的参考样本和策略倍率 |
| 四头实飞 | `work/real_transfer/amov_windows.json` 和同目录 `events/`、`work/history_three_role/centers/`、`work/three_role_history/candidates/w40/`、`work/site_transfer/widths/`、`work/unified_dual/budget_forecasts/` 的隔笔原生预测缓存 |
| 7/10 秒反馈边界对照 | 另将 `results/gate-development/本机配对验证数据与脚本.zip` 解压到工程根。它提供 `work/cap20_verify/` 下的 7/10 秒旧对照记录和 10 秒原生预测缓存 |

目录名沿用原实验，拷贝到服务器后应先用一个世界比对。此前服务器交接协议中的 E40 是冻结比较对象。本版增加 EL40 的结果，比较时应保留两个头、共同倍率、等风险检验，并分别报告新增闭环结果。已完成固定日程结果中的 804.25 是旧场次平均定位数，849 是后续闭环主预算。
