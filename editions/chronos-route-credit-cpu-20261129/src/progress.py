"""Query the registered queue and verified local receipts. Serve only progress data."""
from settings import *
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from html import escape
from functools import lru_cache
import sqlite3
import csv
import time

DB=ROOT/'queue/queue.sqlite'
STATUS={'queued':'排队','running':'运行','completed':'完成','conditional-not-run':'条件未启动','blocked':'阻塞'}
@lru_cache
def catalog():
    with (ROOT/'handoff/catalog.tsv').open() as f:return list(csv.DictReader(f,delimiter='\t'))

def db():
    conn=sqlite3.connect(DB,timeout=60)
    conn.row_factory=sqlite3.Row
    return conn

def init():
    p=read(ROOT/'handoff/protocol.json')
    conn=db()
    conn.executescript("""pragma journal_mode=WAL;
    create table if not exists tasks (id text primary key, category text, catalog text, title text, state text default 'queued', reason text, pid integer, receipt text);
    create index if not exists task_state on tasks(state,category);""")
    def add(id,category,ids,title,dep):
        conn.execute('insert or ignore into tasks(id,category,catalog,title,reason) values(?,?,?,?,?)',(id,category,ids,title,dep))
    for i,title in [('assets','资产及日历预检'),('S02','R16/M8 共同8机及外生流'),('native-E1','1400 共同前缀回归'),('native-E2','1400 MAXAGE 整场账本'),('mechanisms','因果/签发包/调权/告警夹具'),('bank-profile','外库 8/16/32/48 并发测量'),('bank-1024','1024 航次工程库')]:
        add(i,'工程验收',{'S02':'S02','mechanisms':'S03 S04','bank-profile':'S06','bank-1024':'B01'}.get(i,'S01'),title,'工程核验')
    for i in range(48):
        for cohort in ('R16','M8'):
            tag=f'{i:02d}-{cohort}'
            add('panel-'+tag,'E1 正式面板','L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L12 L13',f'{tag} 全部冻结臂及错配消融','冻结及生产验收')
            for a in p['e2']['arms']:
                for s in a['seeds']:
                    add(f'main-{tag}-{a["id"]}-{s}','E2 正式闭环','Q01 Q02 Q03 Q07',f'{tag} {a["id"]} 策略种子 {s} ×0.75','冻结及生产验收')
            for a in ('VALUE-EPW','VALUE-T-EPW'):
                for m in (.45,.60):
                    add(f'risk-{tag}-{a}-{m}','E2 敏感性闭环','Q06',f'{tag} {a} ×{m:.2f}','冻结及生产验收')
    for i in range(12):
        for tempo in ('等速','变速'):
            add(f'lap-{i:02d}-{tempo}','E1 受控面板','L11',f'{i:02d} {tempo} 受控跨圈','冻结及生产验收')
    for split,first,count in [('fit',750000,32),('cal',760000,16),('dev',780000,16)]:
        for i in range(count):
            for c in ('R16','M8'):
                add(f'{split}-{i:02d}-{c}','付费前缀生成','S03 B01 L01',f'{split} {first+i} {c}','开发世界验收')
                if split=='fit':
                    for state in range(8):
                        for u in range(16):
                            add(f'label-{i:02d}-{c}-{state}-{u}','VALUE 训练候选分支','Q05',f'拟合对 {i:02d} {c} 状态 {state} 首购 {u}','共同快照与分支验收')
    for group in catalog():
        key=group['ID']
        # A catalog block aggregates many receipt types. It is not a schedulable replica.
        add('catalog-'+key,'实验目录',key,group['实验块']+' · '+group['比较或验收'],group['数据与阶段'])
        if group['执行']=='条件':
            conn.execute("update tasks set state='conditional-not-run' where id=? and state='queued'",('catalog-'+key,))
    conn.commit()
    conn.close()

def update(id,state,reason='',receipt=None,pid=None):
    if state not in STATUS:raise ValueError(state)
    if state=='completed' and (not receipt or not Path(receipt).is_file()):raise ValueError('缺少回执')
    with db() as c:
        if c.execute('update tasks set state=?,reason=?,receipt=?,pid=? where id=?',(state,reason,str(receipt) if receipt else None,pid,id)).rowcount!=1:raise KeyError(id)

def overview():
    with db() as c:
        groups={}
        for row in c.execute('select category,state,count(*) n from tasks group by category,state'):
            groups.setdefault(row['category'],{})[row['state']]=row['n']
        cats=[dict(r) for r in c.execute("select * from tasks where category='实验目录' order by id")]
    return dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),groups=groups,catalog=cats,cores=48)

def query(params):
    sql='select * from tasks where 1=1'
    args=[]
    for param,key in [('state','state'),('category','category')]:
        if params.get(param):
            sql+=f' and {key}=?'
            args.append(params[param][0])
    if params.get('q'):
        sql+=' and (id like ? or title like ? or catalog like ?)'
        args+=['%'+params['q'][0]+'%']*3
    offset=max(0,int(params.get('offset',['0'])[0]))
    with db() as c:
        total=c.execute('select count(*) from ('+sql+')',args).fetchone()[0]
        rows=[dict(r) for r in c.execute(sql+' order by id limit 150 offset ?',args+[offset])]
    return dict(total=total,offset=offset,rows=rows)

def plain():
    o=overview()
    lines=['Chronos CPU 实验 · '+o['at'],'类别                    合计    完成    运行    排队    阻塞    条件']
    for group,counts in o['groups'].items():
        lines.append(group+'     '+'   '.join(str(x) for x in [sum(counts.values()),*[counts.get(s,0) for s in ('completed','running','queued','blocked','conditional-not-run')]]))
    lines+=['','目录状态']
    for r in o['catalog']:lines.append(f"{r['catalog']}  {STATUS[r['state']]}  {r['title']}  {r['reason']}")
    return '\n'.join(lines)

HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Chronos 实验进度</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#f5f7fa;color:#182a3b;max-width:1160px;margin:30px auto;padding:0 18px}h1,h2{color:#183c52}table{border-collapse:collapse;width:100%;background:white}td,th{padding:7px 11px;text-align:left;border-bottom:1px solid #dee5eb} th{background:#e7eff3} input,select,button{padding:7px;margin:4px}pre{white-space:pre-wrap}#rows{font-size:14px}.scroll{overflow-x:auto}small{color:#405568}</style><h1>Chronos 实验进度</h1><p id="stamp"></p><div id="summary" class="scroll"></div><h2>任务明细</h2><label>类别 <select id="category"></select></label><label>状态 <select id="state"></select></label><input id="q" placeholder="搜索编号、策略或种子"><span id="count"></span><div id="rows" class="scroll"></div><button id="prev">上一页</button><button id="next">下一页</button><pre id="err"></pre>
<script>
let offset=0,total=0;const names={completed:'完成',running:'运行',queued:'排队',blocked:'阻塞','conditional-not-run':'条件未启动'},el=id=>document.getElementById(id);
function table(id,head,rows){const t=document.createElement('table');for(const [i,row] of [head,...rows].entries()){const tr=t.insertRow();for(const v of row){const c=document.createElement(i?'td':'th');c.textContent=v;tr.append(c)}}el(id).replaceChildren(t)}
function choices(id,opts){for(const [v,k] of opts){el(id).add(new Option(k,v))}}
async function refresh(){try {const r=await fetch('api/summary',{cache:'no-store'});if(!r.ok)throw Error(r.status);const a=await r.json();el('stamp').textContent=a.at+' · 每 3 秒刷新 · CPU 配额 48 核';if(!el('category').length){choices('category',[['','全部'],...Object.keys(a.groups).map(s=>[s,s])]);choices('state',[['','全部'],...Object.entries(names)]);el('category').value='实验目录'}table('summary',['计数单位','总数',...Object.values(names)],Object.entries(a.groups).map(([g,c])=>[g,Object.values(c).reduce((a,b)=>a+b,0),...Object.keys(names).map(k=>c[k]||0)]));const params=new URLSearchParams({category:el('category').value,state:el('state').value,q:el('q').value,offset});const b=await (await fetch('api/jobs?'+params,{cache:'no-store'})).json();total=b.total;el('count').textContent='匹配 '+total+' 项';table('rows',['编号','实验','状态','依赖或回执说明'],b.rows.map(row=>[row.id,row.title,names[row.state],row.reason]));el('prev').disabled=!offset;el('next').disabled=offset+150>=total;el('err').textContent=''}catch(e){el('err').textContent='刷新失败 '+e}}
for(const id of ['category','state','q'])el(id).oninput=()=>{offset=0;refresh()};el('prev').onclick=()=>{offset=Math.max(0,offset-150);refresh()};el('next').onclick=()=>{offset+=150;refresh()};refresh();setInterval(refresh,3000)
</script></html>"""

class View(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        url=urlsplit(self.path)
        if url.path=='/':
            data=HTML.encode()
            mime='text/html'
        elif url.path in ('/api/summary','/api/jobs'):
            try:obj=overview() if url.path.endswith('summary') else query(parse_qs(url.query))
            except ValueError:return self.send_error(400)
            data=json.dumps(obj,ensure_ascii=False).encode()
            mime='application/json'
        else:return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('init','serve','status','jobs'))
    ap.add_argument('--state',choices=list(STATUS))
    ap.add_argument('--category')
    ap.add_argument('--q')
    ap.add_argument('--offset',type=int,default=0)
    args=ap.parse_args()
    if args.mode=='init':init()
    elif args.mode=='serve':ThreadingHTTPServer(('127.0.0.1',8765),View).serve_forever()
    elif args.mode=='jobs':
        result=query({k:[v] for k,v in vars(args).items() if v and k!='mode'})
        print('匹配',result['total'],'项')
        for r in result['rows']:print(r['id'],r['title'],STATUS[r['state']],r['reason'],sep='\t')
    else:print(plain())
