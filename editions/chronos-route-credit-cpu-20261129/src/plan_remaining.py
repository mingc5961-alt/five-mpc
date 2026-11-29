from settings import *
from progress import db
import csv,io

def register():
    plan=read(ROOT/'handoff/protocol.json')
    with db() as c:
        def row(id,cat,ids,title,dep):c.execute('insert or ignore into tasks(id,category,catalog,title,reason) values(?,?,?,?,?)',(id,cat,ids,title,dep))
        for a in plan['e2']['arms']:
            for s in a['seeds']:row(f"final-1400-{a['id']}-{s}",'生产验收闭环','S05',f"1400 {a['id']} 种子{s} ×0.75",'真实冻结件')
        for i in range(16):
            for co in ('R16','M8'):
                for arm in ('VALUE-EPW','VALUE-T-EPW'):
                    row(f'coarse-dev-{i:02d}-{co}-{arm}-0','E2 表示消融闭环','Q05',f'{co} {i:02d} {arm} 粗期限','共同 VALUE 标签')
                    row(f'diag-{i:02d}-{co}-{arm}','同状态开发诊断','Q04',f'{co} {i:02d} 从 {arm} 预抽状态','双方真实策略及同未来规则')
        for i in range(48):
            for co in ('R16','M8'):
                row(f'memory-confirm-{i:02d}-{co}','外库与本机回放','L01 L07',f'正式 {co} {i:02d} 逐签发重放','相应正式前缀')
        for i in range(12):
            for t in ('constant','variable'):
                row(f'memory-lap-{i:02d}-{t}','外库与本机回放','L11',f'受控 {i:02d} {t}','对应受控世界')
        row('memory-legacy-1400','外库与本机回放','S05','世界 1400 满库重放','生产件验收')
        buf=io.StringIO();w=csv.writer(buf,delimiter='\t');w.writerow(['任务ID','计数单位','目录ID','实验描述','依赖'])
        w.writerows(c.execute('select id,category,catalog,title,reason from tasks order by category,id'))
        write(ROOT/'queue/计划清单.tsv',buf.getvalue().encode())
if __name__=='__main__':register()
