from settings import *
from progress import db,update,catalog
import csv,io
def register():
    with db() as c:
        def add(key,category,ids,title,why):
            c.execute('insert or ignore into tasks(id,category,catalog,title,reason) values(?,?,?,?,?)',(key,category,ids,title,why))
        for size in (4096,16384):add(f'bank-{size}','外库扩容','B01',f'嵌套库 {size} 航次','1024 级基线与单世界初测')
        for key,title,ids in [('bank-audit','3 次嵌套抽样、召回与组成','B01 B02 B03 B04'),('life-fit','S0、总信任门、P 和告警采纳门','L05 L06 L07 L08 L09 L10'),('value-fit','8 个同结构 VALUE 排序模型','Q05'),('dev-audit','开发主点、同状态诊断与工作点','Q04 Q05 Q06 L12'),('freeze','家族、候选、权重、阈值和种子冻结','S03'),('final-smoke','1400 生产件重验','S05'),('report','配对分析及图表','R01')]:
            add(key,'拟合、冻结与汇总',ids,title,'等待上游实际回执')
        for split,count in [('fit',32),('cal',16),('dev',16)]:
            for i in range(count):
                for co in ('R16','M8'):
                    add(f'memory-{split}-{i:02d}-{co}','外库与本机回放','B01 L07 L09',f'{split} {i:02d} {co} 逐签发重放','付费面板、档案')
        for i in range(48):
            for co in ('R16','M8'):
                add(f'confirm-{i:02d}-{co}','正式前缀生成','L01',f'确认对 {i} {co} 逐前缀 Chronos','生产验收')
        for i in range(16):
            for co in ('R16','M8'):
                tag=f'{i:02d}-{co}'
                for a in read(ROOT/'handoff/protocol.json')['e2']['arms']:
                    for s in a['seeds']:
                        add(f"dev-{tag}-{a['id']}-{s}",'E2 开发闭环','Q05 Q06',f"{tag} {a['id']} 种子 {s} ×0.75",'拟合与分支标签')
                for a in ('VALUE-EPW','VALUE-T-EPW'):
                    for m in (.45,.6):
                        add(f'risk-dev-{tag}-{a}-{m}','E2 开发闭环','Q06',f'{tag} {a} ×{m}','拟合与分支标签')
        add('initial-panel','工程验收','S03 S04','1400 空间和时间库真实前缀重放','开发库')
    update('initial-panel','completed','805 前缀，748 有候选，无自然完成旧圈',ROOT/'receipts/initial-panel.json')
    update('catalog-S01','completed','已核验规定的 Chronos、日历及无线账本，N01 按用户说明跳过；浮点差异见回执',ROOT/'receipts/native-acceptance.json')
    for key,reason in [('S03','真实付费历史与因果数据分离已接入；等待穿透测试'),('S04','已完成方向及重复票夹具和 1400 工程检索；等待真实门重验'),('S06','已测库和原生前向，并发阶段计量中'),('B01','首级 1024 航次完成，后续规模排队')]:
        update('catalog-'+key,'running',reason)
    from datetime import datetime
    streams=[]
    for s,base,n in [('fit',750000,32),('cal',760000,16),('dev',780000,16),('confirm',790000,48),('controlled',800000,12)]:
        for i in range(n):
            streams.append(dict(split=s,logical_pair=i,candidate_seed=base+i,instances=['constant','variable'] if s=='controlled' else ['R16','M8'],status='pending family and physical freeze' if s in ('confirm','controlled') else 'development allocation'))
    put(ROOT/'queue/splits.json',streams)
    with db() as c:
        rows=c.execute('select id,category,catalog,title,reason from tasks order by category,id')
        buf=io.StringIO();writer=csv.writer(buf,delimiter='\t');writer.writerow(['任务ID','计数单位','目录ID','实验描述','初始说明']);writer.writerows(rows)
        write(ROOT/'queue/计划清单.tsv',buf.getvalue().encode())
if __name__=='__main__':register()
