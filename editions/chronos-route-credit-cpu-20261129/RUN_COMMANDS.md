# 本机运行入口

实验根目录是 /data/chen/chronos_dual。实验 Python 为 /data/chen/server_assessment/venv/bin/python。旧工作树只读，输出、队列、外库和缓存写入新根。

## 已执行并取得回执

以下命令均在实验根目录执行。第一行校验原始交接；后续命令产生本次工程和开发回执。

```bash
cd /data/chen/chronos_dual
(cd handoff && sha256sum -c SHA256SUMS && python3 check_package.py)
/data/chen/server_assessment/venv/bin/python -B src/manifest.py
/data/chen/server_assessment/venv/bin/python -B src/scenes.py
/data/chen/server_assessment/venv/bin/python -B src/bank.py
/data/chen/server_assessment/venv/bin/python -B src/native_regression.py
/data/chen/server_assessment/venv/bin/python -B src/accept.py
/data/chen/server_assessment/venv/bin/python -B src/panels.py
/data/chen/server_assessment/venv/bin/python -B run_cpu.py profile
python3 -B src/progress.py status
```

首轮世界 1400 按 10/20 m 滞回与 40 m 锚间隔实测，16 架均无自然完成圈。工程回执 initial-panel.json 保存这次观测。另用相同付费流比较锚尺度（receipts/lap-profile.txt）。开发起点采用 6/12 m 滞回、18 m 间隔，保留原有 30° 同向及离开后重新进入约束。生产件固定设置并重做验收。

## 队列与进度

```bash
cd /data/chen/chronos_dual
python3 -B run_cpu.py watch
python3 -B src/progress.py jobs --state running
python3 -B src/progress.py jobs --category 'E2 正式闭环' --q VALUE-EPW --offset 0
```

网页由服务器 127.0.0.1:8765 提供。已登录的 code-server 在同源路径 /proxy/8765/ 转发。下载 queue/计划清单.tsv 可查看逐任务清单；queue/模块对照.tsv 将科学子对照映射到 36 个名录项。实时进度.html 与 实时进度.txt 每五秒重新生成。

后台前缀计算入口为 src/prefix_batch.py。src/controller.py 通过进程锁接管已运行阶段，依次接续外库扩容、回放拟合、VALUE 标签、开发、冻结、生产件验收、确认与报告。已启动的控制进程独立于 SSH 会话。阶段工作命令记录在 src/controller.py 的 STEPS，具体标准输出与错误在 logs 下。运行期间可查看 queue/controller.json，异常回执在 queue/last-failure.json。整机或容器被重建后，持久卷仍在时可从实验根用 python3 -B src/controller.py 恢复。进度服务、导出与实验各自运行。

当前运行窗口按北京时间 2026-11-29 上午 10:00 做一次状态记录，队列持续到实验处置完毕。清理操作已停用。
