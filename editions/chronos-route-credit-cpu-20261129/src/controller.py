"""Unattended local runner. Current work survives SSH disconnects and the UI closing."""
from settings import *
import datetime as dt
import fcntl
import subprocess
import time
from zoneinfo import ZoneInfo
from progress import db,update

UNTIL=dt.datetime(2026,11,29,10,tzinfo=ZoneInfo('Asia/Shanghai'))
STEPS=[('prefix-batch','src/prefix_batch.py','receipts/prefix-batch.json'),
       ('upper-bank','run_cpu.py','bank/draws.json'),
       ('replay-fit','run_cpu.py','receipts/life-fit.json'),
       ('value-labels','run_cpu.py','receipts/values.json'),
       ('development','run_cpu.py','receipts/development.json'),
       ('freeze','run_cpu.py','freeze.json'),
       ('final-smoke','run_cpu.py','smoke_acceptance.json'),
       ('confirmation-e1','run_cpu.py','receipts/confirmation-e1.json'),
       ('confirmation-e2','run_cpu.py','receipts/confirmation-e2.json'),
       ('report','run_cpu.py','receipts/report.json')]

def listen():
    import socket
    try:
        with socket.create_connection(('127.0.0.1',8765),timeout=2):return True
    except OSError:return False

def start(cmd,log):
    with (ROOT/'logs'/log).open('ab',buffering=0) as out:
        return subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True)

def locked(name):
    with (ROOT/'queue'/name).open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False

def sample():
    fields=dict(line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())
    return time.time(),int(fields['usage_usec']),int(Path('/sys/fs/cgroup/memory.current').read_text())

def main():
    guard=(ROOT/'queue/controller.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prev=sample()
    proc=None;attempts={};stage='';last=None
    first=dt.datetime.now().astimezone().isoformat(timespec='seconds')
    while True:
        if not listen():start(['python3','-B','src/progress.py','serve'],'progress.log')
        if not locked('export.lock'):start(['python3','-B','src/live_export.py'],'export.log')
        from reconcile import sync
        sync()
        if (ROOT/'receipts/report.json').is_file():
            with db() as conn:conn.execute("update tasks set state='completed',reason='主表、区间与资源回执',receipt=? where id='report'",(str(ROOT/'receipts/report.json'),))
        t,c,b=sample()
        cores=(c-prev[1])/1e6/max(t-prev[0],.001);prev=t,c,b
        item=next((v for v in STEPS if not (ROOT/v[2]).is_file()),None)
        if proc is not None and proc.poll() is not None:
            if proc.returncode or not (ROOT/last[2]).exists():
                attempts[last[0]]=attempts.get(last[0],0)+1
                info=f'退出码 {proc.returncode}；日志 {ROOT}/logs/{last[0]}.log'
                put(ROOT/'queue/last-failure.json',dict(stage=last[0],reason=info,attempt=attempts[last[0]],at=t))
            proc=None
        if item and proc is None:
            name,script,receipt=item
            if name=='prefix-batch' and locked('prefix.lock'):
                stage='prefix-batch'
            elif attempts.get(name,0)<3:
                args=[str(PYTHON),'-B',script]+([] if script!='run_cpu.py' else [name])
                proc=start(args,name+'.log')
                last=item;stage=name
            else:
                stage=name+' 阻塞，详见 last-failure.json'
                if t-read(ROOT/'queue/last-failure.json')['at']>=900:attempts[name]=0
        if dt.datetime.now(UNTIL.tzinfo)>=UNTIL and not (ROOT/'receipts/morning-check.json').exists():
            put(ROOT/'receipts/morning-check.json',dict(at=dt.datetime.now().astimezone().isoformat(timespec='seconds'),phase=stage,live_queue=read(ROOT/'queue/summary.json'),memory_bytes=b,cpu_cores=round(cores,2)))
        if not item and not proc:
            stage='排程已完成，保持监测至预约复核'
            if dt.datetime.now(UNTIL.tzinfo)>=UNTIL and not (ROOT/'receipts/morning-check.json').exists():
                proc=start([str(PYTHON),'-B','run_cpu.py','morning-check'],'morning-check.log')
                last=('morning-check','','receipts/morning-check.json')
            if (ROOT/'receipts/morning-check.json').is_file():stage='已完成并已复核'
        state=dict(started=first,as_of=dt.datetime.now().astimezone().isoformat(timespec='seconds'),minimum_monitor_until=UNTIL.isoformat(),stage=stage,pid=os.getpid(),child=proc.pid if proc else None,cgroup_cores=round(cores,2),memory_GiB=round(b/2**30,2),cpu_quota=48,attempts=attempts)
        put(ROOT/'queue/controller.json',state)
        with (ROOT/'logs/resource-samples.csv').open('a') as f:f.write(f"{t:.2f},{stage},{cores:.3f},{b}\n")
        time.sleep(20)
if __name__=='__main__':main()
