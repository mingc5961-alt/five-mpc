"""Independent CPU replay of the published E1 native panel and E2 MAXAGE baseline."""
from settings import *
import csv
import gzip
import io
import pickle
import time
import resource
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
from scenes import legacy_world
import numpy as np

def model():
    import torch
    from chronos import Chronos2Pipeline
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    net=Chronos2Pipeline.from_pretrained(str(BACKBONE),device_map='cpu',dtype=torch.float32).model
    net.load_state_dict(torch.load(LEGACY/'training/Chronos-2/7/best.pt',weights_only=True,map_location='cpu'))
    net.requires_grad_(False).eval()
    assert all(p.dtype==torch.float32 and p.device.type=='cpu' for p in net.parameters())
    return net

def forward(history):
    import torch
    from train_chronos_long import context
    from refine.models import forecast
    obs=history[-1]
    x,mask,origin=context(np.asarray([o.t for o in history]),np.asarray([o.position for o in history]),obs.t)
    with torch.inference_mode():
        result=net(context=torch.tensor(x.T.copy(),dtype=torch.float32),context_mask=torch.tensor(np.stack([mask]*3),dtype=torch.float32),group_ids=torch.zeros(3,dtype=torch.long),num_output_patches=2)
        ids=[list(net.chronos_config.quantiles).index(q) for q in (.1,.5,.9)]
        quant=result.quantile_preds[:,ids,:20].permute(2,0,1).numpy()
        return forecast(quant+origin[None,:,None],obs)

def per_origin(job):
    stream,i=job
    hist=histories[stream][i]
    c,w=forward(hist)
    return stream,i,c,w

def schedule():
    rng=np.random.default_rng(86921+41000+1400)
    t=.0031
    order=np.arange(16)
    while t<180:
        for u in order:
            if t>180:return
            yield int(u),t
            t+=.186+rng.uniform(0,.075)
        order=rng.permutation(16)

def chronological():
    origins=np.zeros(16)
    for i,(start,end) in enumerate(calendar):
        u=i if i<16 else int(np.argmax(start/1e6-origins))
        t=start/1e6+.0031
        origins[u]=t
        yield u,t

def pin_worker():
    allowed=sorted(os.sched_getaffinity(0))
    # Use physical cores before SMT siblings and stripe over sockets.
    slots=allowed[:24]+[n for n in allowed if 64<=n<88]
    if len(set(slots))!=48:slots=allowed
    ix=mp.current_process()._identity[-1]-1
    os.sched_setaffinity(0,{slots[ix%len(slots)]})

def e2_audit(outputs):
    from refine.network import frontier
    from routeclock.radio import Radio
    from routeclock.scheduler import choose_actions,TokenBucket
    from runtime.fast_ledger import DeferredLedger
    ref=read(ROOT/'refs/E2/receipts/final-smoke/1400_MAXAGE_s0_m0.75.json')
    radio=Radio(world.cfg)
    radio.threshold-=5
    ledger=DeferredLedger(world.cfg,world,radio,0.,180.)
    bucket=TokenBucket(.0031,3/180)
    slots=[SimpleNamespace(origin=0.,center=None,action=None,front=[]) for _ in range(16)]
    factors=pickle.loads((LEGACY/'tubes/Chronos-2/7/bundle.pkl').read_bytes())['factors']['native']
    now=0.
    events=[]
    for i,((u,t),(start_us,end_us)) in enumerate(zip(streams['E2'],calendar,strict=True)):
        c,w=outputs['E2',i]
        start=start_us/1e6
        assert start+1e-10>=bucket.ready(start) and round(t*1e6)==end_us
        ledger.advance(now,start,slots,False)
        bucket.consume(start)
        ledger.advance(start,t,slots,True)
        s=slots[u]
        s.origin,s.center=t,c
        s.front=frontier(radio,c,w,.75*factors)
        fs=[[] if v is not s and (v.action is None or v.origin+v.action.interval<=t) else [a for a in v.front if v.origin+a.interval>t] for v in slots]
        for v,a in zip(slots,choose_actions(fs,.0031,3/180),strict=True):
            v.action=a
        events.append([u,start_us,end_us])
        now=t
    ledger.advance(now,180.,slots,False)
    result=ledger.result(.0031,3/180)
    assert ref['events']==events and abs(sum(result['ledger_s'])-180)<1e-6
    return dict(events=events,result=result,reference=ref['result'],exact_result=result==ref['result'],events_equal=True)

def run():
    global world,net,histories,streams,calendar
    sys.path.append(str(LEGACY))
    begin=time.monotonic()
    world=legacy_world()
    calendar=read(ED/'E2/calendar_849.json')
    streams=dict(E1=list(schedule()),E2=list(chronological()))
    histories={}
    for name,events in streams.items():
        previous=[[] for _ in range(16)]
        histories[name]=[]
        for u,t in events:
            previous[u].append(world.observe(u,t))
            histories[name].append(tuple(previous[u]))
    path=ROOT/'refs/E1/prefix_index/development/1400'
    assert digest(path/'prefixes.pkl')==read(path/'receipt.json')['sha256']
    refs=pickle.loads((path/'prefixes.pkl').read_bytes())
    net=model()
    from refine.models import forecast
    from train_chronos_long import context
    c,w=forward(histories['E1'][0])
    assert np.isfinite(c).all() and np.isfinite(w).all()
    jobs=[(n,i) for n,s in streams.items() for i in range(len(s))]
    outputs={}
    start=time.monotonic()
    cpu_start=resource.getrusage(resource.RUSAGE_CHILDREN)
    with ProcessPoolExecutor(48,mp_context=mp.get_context('fork'),initializer=pin_worker) as pool:
        futs=[pool.submit(per_origin,j) for j in jobs]
        for f in as_completed(futs):
            n,i,c,w=f.result()
            outputs[n,i]=c,w
            if len(outputs)%32==0:
                put(ROOT/'queue/native-progress.json',dict(pid=os.getpid(),done=len(outputs),total=len(jobs),wall_s=time.monotonic()-start))
    elapsed=time.monotonic()-start
    cpu_end=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu=cpu_end.ru_utime+cpu_end.ru_stime-cpu_start.ru_utime-cpu_start.ru_stime
    from routeclock.radio import array_gain
    from routeclock.geometry import angles
    age=np.arange(501)*.02
    ref_scores={}
    with gzip.open(ROOT/'refs/E1/scores/final-smoke/1400.csv.gz','rt') as f:
        for r in csv.DictReader(f):ref_scores[int(r['uid']),float(r['t'])]=float(r['true_life'])
    counts=dict(prefixes=0,centers_equal=0,widths_equal=0,observations_equal=0,life_equal=0,life_total=len(ref_scores))
    counts.update(max_center_abs_m=0.,max_width_abs_rad=0.)
    for i,(u,t) in enumerate(streams['E1']):
        c,w=outputs['E1',i]
        uid,obs,_,_,_,cc,ww=refs[i]
        counts['max_center_abs_m']=max(counts['max_center_abs_m'],float(np.max(abs(cc-c))))
        counts['max_width_abs_rad']=max(counts['max_width_abs_rad'],float(np.max(abs(ww-w))))
        counts['prefixes']+=1
        counts['centers_equal']+=int(np.array_equal(cc,c))
        counts['widths_equal']+=int(np.array_equal(ww,w))
        counts['observations_equal']+=int(u==uid and t==obs.t and np.array_equal(histories['E1'][i][-1].raw,obs.raw))
        if (u,t) in ref_scores:
            truth=np.stack([np.interp(t+age,world.times,col) for col in world.positions[u].T],-1)
            pred=np.stack([np.interp(age,np.arange(21)*.5,col) for col in c.T],-1)
            bad=np.flatnonzero(10*np.log10(1024/array_gain(angles(pred),angles(truth),(32,32)))>3)
            life=age[max(0,bad[0]-1)] if len(bad) else 10.
            counts['life_equal']+=int(life==ref_scores[u,t])
    put(ROOT/'receipts/native-E1.json',counts)
    put(ROOT/'receipts/profile-native.json',dict(workers=48,forwards=len(jobs),wall_s=elapsed,child_cpu_s=cpu,mean_worker_cores=cpu/elapsed,setup_s=start-begin,child_max_rss_KiB=cpu_end.ru_maxrss))
    put(ROOT/'receipts/native-E2.json',e2_audit(outputs))
    write(ROOT/'receipts/native-1400.pkl',pickle.dumps(outputs,protocol=5))

if __name__=='__main__':run()
