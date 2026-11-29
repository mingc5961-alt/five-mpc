"""Update catalog aggregates using saved receipts, independently of running workers."""
from settings import *
from progress import db,update
from collections import defaultdict
from datetime import datetime
import time

def sync():
    paths={
        'S03':'receipts/clone-and-causal.json','S04':'smoke_acceptance.json','S05':'smoke_acceptance.json',
        'B01':'receipts/bank-audit.json','B02':'receipts/bank-audit.json','B03':'receipts/bank-audit.json','B04':'receipts/bank-audit.json',
        'Q01':'receipts/confirmation-e2.json','Q04':'receipts/development.json',
        'L01':'receipts/confirmation-e1.json','L02':'receipts/confirmation-e1.json','L03':'receipts/confirmation-e1.json','L04':'receipts/confirmation-e1.json','L08':'receipts/confirmation-e1.json','L10':'receipts/confirmation-e1.json','L11':'receipts/confirmation-e1.json',
        'S06':'receipts/resource-final.json','Q05':'receipts/feature-contrast.json','Q06':'report/risk-transfer.csv',
        'L05':'receipts/fusion-audit.json','L06':'receipts/representation-audit.json','L07':'report/paired-contrasts.csv','L09':'report/warning-matched.csv','L12':'report/risk-transfer.csv','L13':'report/participation.csv',
        'Q02':'report/paired-contrasts.csv','Q03':'report/E2-14-methods.csv','Q07':'report/paired-contrasts.csv','R01':'receipts/report.json'}
    with db() as c:
        current={r['id']:r['state'] for r in c.execute("select id,state from tasks where category='实验目录'")}
    for key,f in paths.items():
        if (ROOT/f).exists() and current.get('catalog-'+key)!='completed':
            update('catalog-'+key,'completed','依据 '+f,ROOT/f)
    with db() as c:
        groups={r[0]:r[1] for r in c.execute("select category,count(*) from tasks where state='running' group by category")}
    for cat,keys in [('外库与本机回放',['L07','L09']),('E2 开发闭环',['Q04','Q06']),('E2 正式闭环',['Q01','Q02','Q03','Q07']),('VALUE 训练候选分支',['Q05']),('外库扩容',['B01']),('E1 正式面板',['L01','L02','L03','L04','L08','L10','L12','L13'])]:
        if groups.get(cat):
            for key in keys:
                if current.get('catalog-'+key)=='queued':update('catalog-'+key,'running',f'{cat} 子任务正在执行')
if __name__=='__main__':sync()
