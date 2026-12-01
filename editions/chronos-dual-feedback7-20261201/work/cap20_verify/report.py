"""Export matched local field/simulation summaries and a verified replication archive."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT/'outputs'/'两处修复本机实测'
ARMS = {'legacy':'旧版', 'feedback_only':'仅修反馈', 'entry_only':'仅扩入口', 'both':'两处均修'}
MODELS = {'raw':'未微调', 'tuned':'微调'}
METRICS = ['position_m','position_m_3s','angle_deg','beam_pass_pct','life_s','issued_s',
           'valid_hold_s','missed_s','unsafe_s','deadline_mae_s']
PAIRS = [('feedback_only','legacy'),('entry_only','legacy'),('both','legacy'),
         ('both','feedback_only'),('both','entry_only')]


def collect():
    means, effects, changes = [], [], []
    for folder, cadence, count in [('seven',7,25),('ten',10,17)]:
        data = pd.read_csv(HERE/folder/'events.csv.gz')
        assert not data.duplicated(['flight','ordinal','backbone','arm']).any()
        assert len(data)==59*count*8 and set(data.arm)==set(ARMS) and data.date.nunique()==13
        panels = [('all',data)]
        if cadence==7:
            panels.append(('common13',data[data.ordinal%2==1]))
        for panel,tab in panels:
            for b in MODELS:
                d=tab[tab.backbone==b]
                grouped=d.groupby(['date','flight','arm'])[METRICS].mean().unstack('arm')
                arms={a:grouped.xs(a,axis=1,level='arm') for a in ARMS}
                tags=dict(cadence_s=cadence,panel=panel,backbone=b)
                for a,values in arms.items():
                    mask=d.arm==a
                    counts=d.loc[mask,'choice'].value_counts()
                    means.append(dict(**tags,arm=a,n=int(mask.sum()),**values.mean().to_dict(),
                                      **{k:int(counts.get(k,0)) for k in ['native','local','external']}))
                estimands={f'{a}-{base}':arms[a]-arms[base] for a,base in PAIRS}
                estimands['interaction']=arms['both']-arms['feedback_only']-arms['entry_only']+arms['legacy']
                for name,delta in estimands.items():
                    days=delta.groupby('date')
                    sizes=days.size().to_numpy()
                    rng=np.random.default_rng(20261130)
                    weights=rng.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)),size=5000)
                    boot=(weights@days.sum().to_numpy())/(weights@sizes)[:,None]
                    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
                    for j,m in enumerate(METRICS):
                        effects.append(dict(**tags,contrast=name,metric=m,delta=delta[m].mean(),
                                            lo95=lo[j],hi95=hi[j],n_flights=len(delta),n_dates=len(sizes)))
                hold=d.pivot(index=['flight','ordinal'],columns='arm',values='issued_s')
                changes.append(dict(**tags,issues=len(hold),changed_hold=int((hold.nunique(axis=1)>1).sum())))
    return pd.DataFrame(means),pd.DataFrame(effects),pd.DataFrame(changes)


def export():
    OUT.mkdir(parents=True,exist_ok=True)
    means,effects,changes=collect()
    means.to_csv(OUT/'实飞四方案均值.csv',index=False,encoding='utf-8-sig')
    effects.to_csv(OUT/'实飞配对差与区间.csv',index=False,encoding='utf-8-sig')
    sim=pd.read_csv(HERE/'sim/summary.csv')
    ctrl=pd.read_csv(HERE/'control_flights.csv')
    assert ctrl.flight.nunique()==59 and (ctrl.max_coordinate_delta_m==0).all()
    lines=['# 两处机制修复的本机配对实测','',
           'E1 固定付费观测回放。四种方案按是否改反馈、是否扩入口作二乘二对照。每个对照内共用定位、骨干、候选生成参数、误差管、几何期限头 G、无线阵列与评分真值。'
           '两处机制均不更新 Chronos 权重。','',
           '实飞为同一批已研究的 59 个 AMOVFLY 规律航次，13 个采集日。每航次 180 秒，7 秒档有 25 个定位起点，10 秒档有 17 个。'
           '10 秒档从原遥测重新取样，用这份定位历史对原始与微调 Chronos 分别做 CPU 前向。主表逐航次等权，采用各日程全部合格起点。'
           '7 秒档的共同 13 起点另在 CSV 中报告。各日程对应的绝对值受定位时刻与观测历史影响，方法效应均在同日程内配对估计。','',
           '位置、指向与 3 dB 通过率取 2、3、5 秒处的平均，并单列 3 秒位置主要终点。寿命为给定站位和阵列下的首次 3 dB 几何失效时间，最高 10 秒。'
           '有效签发时间取签发期限与几何寿命的较小值。错失为提前放弃的可用秒数，超期为失效后仍准入的秒数。','',
           '## 实飞全起点绝对值','',
           '|间隔|骨干|方案|位置 m|3 秒位置 m|指向 °|3 dB 通过 %|寿命 s|签发 s|有效签发 s|错失 s|超期 s|期限 MAE s|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in means[means.panel=='all'].itertuples():
        nums='|'.join(f'{getattr(r,m):.4f}' for m in METRICS)
        lines.append(f'|{r.cadence_s} s|{MODELS[r.backbone]}|{ARMS[r.arm]}|{nums}|')
    lines+=['','## 实飞改善归因','',
            '前三列百分比为相对同骨干旧版减少的平均位置误差。正数表示改善。最后两列为在新反馈门控上再开放外库时误差的变化，正数表示误差增大。'
            '区间按采集日做 5,000 次配对重采样，均为逐项区间。','',
            '|日程|骨干|只修反馈|只扩入口|两处均修|外库额外位置差及 95% 区间 m|外库额外指向差及 95% 区间 °|',
            '|---|---|---:|---:|---:|---|---|']
    for (cad,b),g in means[means.panel=='all'].groupby(['cadence_s','backbone']):
        p=g.set_index('arm').position_m
        pct='|'.join(f'{100*(p.legacy-p[a])/p.legacy:+.2f}%' for a in list(ARMS)[1:])
        selected=effects[(effects.cadence_s==cad)&(effects.backbone==b)&(effects.panel=='all')&
                         (effects.contrast=='both-feedback_only')].set_index('metric')
        intervals=[]
        for m in ['position_m','angle_deg']:
            row=selected.loc[m]
            intervals.append(f'{row.delta:+.3f} [{row.lo95:+.3f}, {row.hi95:+.3f}]')
        lines.append(f'|{cad} s|{MODELS[b]}|{pct}|'+'|'.join(intervals)+'|')
    lines+=['','## 几何收益和签发','']
    for r in changes[changes.panel=='all'].itertuples():
        lines.append(f'- {r.cadence_s} 秒、{MODELS[r.backbone]}。四种方案的 G 签发期限在 {r.issues} 个起点中有 {r.changed_hold} 个出现差异。')
    lines+=['','3.5 秒和 14 秒日程均使用原 59 个航次做回归，检索数据、两种骨干所选中心及动作均逐笔相等。'
            '3.5 秒每骨干 2,891 个起点、14 秒每骨干 767 个起点。','',
            '## 固定定位下的仿真回放','',
            '复用四个配对种子的全规律与半规律半随机世界，共八场。每机原预约序号隔笔保留。'
            '下表给出两处均修减去旧版的差，各场景内世界等权，只在仍有完整后续真值的起点计分。','',
            '|机群|骨干|位置差 m|指向差 °|通过率差 百分点|寿命差 s|','|---|---|---:|---:|---:|---:|']
    for (scene,b),g in sim[sim.panel=='all_eligible'].groupby(['scene','backbone']):
        p=g.set_index('arm')
        nums='|'.join(f'{p.at["both",m]-p.at["legacy",m]:+.4f}' for m in ['position_m','angle_deg','beam_pass_pct','life_s'])
        lines.append(f'|{scene}|{MODELS[b]}|{nums}|')
    lines+=['','R16 为旧全规律组，M8 为旧均衡混合组。每种组成仅四个独立世界，逐世界差与四方案绝对数值见数据包。'
            '混合组内每一类飞机各有 768 个合格起点。联合修复使规律机未微调、微调的位置误差分别减少约 1.840 m 和 0.282 m；随机机分别多 0.020 m 和 0.001 m。'
            '实飞的运动轨迹来自实测，波束结果使用几何回放。本次实验没有重新分配下一笔定位，无法据此给出闭环净吞吐提升。']
    summary=[
        '## 验证结论','',
        '1. 实飞 7 秒档只修付费反馈，未微调和微调骨干的位置误差平均下降 11.71% 和 1.74%，指向误差分别减少 0.303° 和 0.015°。'
        '10 秒档同一修复使未微调骨干位置误差下降 3.56%，微调骨干反而增加 1.30%。',
        '2. 10 秒档后三个点恰好跨 20 秒。885 个已有三点的起点中有 884 个取得候选。保持新反馈门控并开放这批候选，'
        '相对仅修反馈，未微调与微调骨干的位置误差分别增加 0.249 m 和 0.179 m，指向误差分别增加 0.167° 和 0.084°。'
        '这是当前 20 秒边界在这组航次上的直接证据。',
        '3. 仿真的四种机群与骨干组合均出现联合改善，但实飞微调骨干在 10 秒档的 3 dB 通过率下降 2.19 个百分点，几何寿命缩短 0.193 秒。'
        '现有结果支持按定位间隔与骨干报告适用范围。检索资格、中心选支和时限签发需要分别评价。',
        ''
    ]
    lines[2:2]=summary
    (OUT/'验证报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    sources=[]
    for p in HERE.rglob('*'):
        if p.is_file() and p.suffix in ('.py','.gz','.csv','.json','.npz') and '__pycache__' not in p.parts:
            sources.append((p,p.relative_to(ROOT).as_posix()))
    assert len(list((HERE/'ten/native').glob('*.npz')))==59
    for name in ['验证报告.md','实飞四方案均值.csv','实飞配对差与区间.csv']:
        sources.append((OUT/name,name))
    target=OUT/'本机配对验证数据与脚本.zip'
    with ZipFile(target,'w',compression=ZIP_DEFLATED) as z:
        hashes=[]
        for p,name in sources:
            content=p.read_bytes()
            z.writestr(name,content)
            hashes.append(sha256(content).hexdigest()+'  '+name)
        z.writestr('SHA256SUMS.txt','\n'.join(hashes)+'\n')
    with ZipFile(target) as z:
        assert z.testzip() is None
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            h,n=line.split('  ',1)
            assert sha256(z.read(n)).hexdigest()==h
    print(changes.to_string(index=False),flush=True)


if __name__=='__main__':
    export()
