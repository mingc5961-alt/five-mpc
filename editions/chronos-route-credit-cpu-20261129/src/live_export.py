from settings import *
from progress import overview,plain,query,STATUS,db
from collections import Counter
from html import escape
import time
import fcntl
import shutil

def export():
    o=overview()
    counts=Counter()
    for k,v in o['groups'].items():
        if k!='实验目录':counts.update(v)
    current=[]
    for state in ('running','blocked'):
        current+=query({'state':[state]})['rows']
    title='已登记工作单元 '+str(sum(counts.values()))+' · '+' / '.join(STATUS[k]+' '+str(counts[k]) for k in STATUS)
    content=title+'\n'+plain()+'\n\n运行与阻塞的明细\n'+'\n'.join(f"{r['id']}  {r['title']}  {r['reason']}" for r in current)
    write(ROOT/'实时进度.txt',(content+'\n').encode())
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="5"><meta name="viewport" content="width=device-width"><title>Chronos 实时进度</title><style>body{font:16px/1.6 system-ui;color:#172e40;max-width:1100px;margin:2em auto;padding:0 1em}pre{white-space:pre-wrap;line-height:1.65}</style><h1>Chronos 实时进度</h1><p>每 5 秒刷新。按条件检索全部任务，可通过已登录的 code-server 打开 <a href="/proxy/8765/">端口 8765 进度页</a>。</p><pre>'+escape(content)+'</pre></html>'
    write(ROOT/'实时进度.html',html.encode())
    put(ROOT/'queue/summary.json',dict(as_of=o['at'],registered_work_units=sum(counts.values()),work_unit_states=dict(counts),groups=o['groups']))
if __name__=='__main__':
    guard=(ROOT/'queue/export.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        export()
        time.sleep(5)
