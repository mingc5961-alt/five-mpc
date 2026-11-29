from settings import *
from datetime import datetime
from progress import db
import numpy as np

def estimate():
    native=read(ROOT/'receipts/profile-native.json')
    bank=read(ROOT/'receipts/bank-profile.json')
    b=read(ROOT/'receipts/bank-1024.json')
    panel=read(ROOT/'receipts/initial-panel.json')
    lines=['# CPU 资源预算',datetime.now().astimezone().isoformat(timespec='seconds'),'',
           'cgroup 配额 48 核、内存 96 GiB。单进程单数学线程，原生模型 FP32。下列并发速率已经包含该批的所有工作进程。','',
           '|并发进程|相同 48 航次耗时（秒）|航次/秒|各进程最大 RSS（MiB）|','|---:|---:|---:|---:|']
    for v in bank:lines.append(f"|{v['workers']}|{v['wall_s']:.2f}|{v['rate']:.2f}|{v['worker_peak_KiB']/1024:.1f}|")
    lines+=['',f"实际生成首级 1024 航次并写盘用时 {b['wall_s']:.2f} 秒，轨迹 {b['written_bytes']/2**20:.1f} MiB。按此速率，后续 15360 航次净生成约 {15360/b['rate']/60:.1f} 分钟；索引及抽样审计另计。",'',
        f"旧 1400 的 E1 与 E2 共 {native['forwards']} 次新前向，48 进程用时 {native['wall_s']:.2f} 秒，工作进程合计 {native['child_cpu_s']:.1f} CPU 秒，平均占用 {native['mean_worker_cores']:.2f} 核。吞吐 {native['forwards']/native['wall_s']:.2f} 前缀/秒，含约 {native['setup_s']:.1f} 秒的串行准备需另外计入。单进程峰值 RSS {native['child_max_rss_KiB']/2**20:.2f} GiB；共享权重的 RSS 不可按进程直接相加。",'',
        f"1,024 库的 1400 世界重放（含重新生成世界、索引、两种检索及持久化）总计 {panel['seconds']:.1f} 秒，{panel['prefixes']} 个前缀。这个数不能直接作为满库或 E2 的估时。",'',
        '## 有独立资源数据的估时','',
        '|阶段|小并发（8 进程）|中并发（16 进程）|48 进程|','|---|---:|---:|---:|',
        '|后续 15360 航次纯生成量级（分钟）|'+ '|'.join(f"{15360/bank[i]['rate']/60:.1f}" for i in [0,1,3])+'|',
        '', '逐端点耗时、命中/新推理次数、冷暖与资源样本进入 episodes、receipts 和 logs/resource-samples.csv。E2 正式主格、敏感性、开发、8192 分支以及库/拟合分别计量。当前没有本版各策略的完整并行吞吐测量前，整批 ETA 保持未定。']
    prefix=[read(p) for p in (ROOT/'prefixes').glob('*/receipt.json') if p.parent.name.startswith(('dev-','fit-','cal-'))]
    if prefix:
        rate=sum(r['count'] for r in prefix)/sum(r['seconds'] for r in prefix)*48
        lines+=['',f'已有 {len(prefix)} 个新世界的完整回执。按其任务耗时等效折合 48 并发约 {rate:.2f} 前缀/秒；含世界构造和离线评测。']
    write(ROOT/'runtime_estimate.md',('\n'.join(lines)+'\n').encode())
if __name__=='__main__':estimate()
