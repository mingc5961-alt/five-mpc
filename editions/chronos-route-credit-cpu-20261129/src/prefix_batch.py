"""Generate new paid streams, isolated native forecasts and evaluator-only labels."""
from settings import *
from scenes import PairedWorld
from signals import PROBES, lifespan
from progress import update,db
from native_regression import pin_worker
import native_regression as native
import csv
import fcntl
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import pickle
import struct
import time
import numpy as np

SEEDS={'fit':(750000,32),'cal':(760000,16),'dev':(780000,16),'confirm':(790000,48)}
def stream(k):
    rng=np.random.default_rng(86921+41000+k)
    t=.0031
    rnd=0
    while t<180:
        for u in np.arange(16) if rnd==0 else rng.permutation(16):
            if t>180:return
            yield int(u),float(t)
            t+=.186+rng.uniform(0,.075)
        rnd+=1

def history_digest(h,o):
    values=np.r_[o.t,o.position,np.asarray(o.covariance).ravel(),o.radial_velocity,o.radial_std,o.raw]
    return hashlib.sha256(bytes.fromhex(h)+np.asarray(values,dtype='<f8').tobytes()).hexdigest()

def make(job):
    split,ix,cohort=job
    k=SEEDS[split][0]+ix
    id=f'{split}-{ix:02d}-{cohort}'
    start=time.monotonic()
    dst=ROOT/'prefixes'/id
    rec=dst/'receipt.json'
    files=[dst/'paid.pkl',dst/'evaluation.pkl']
    spec=identity
    if rec.is_file() and read(rec)['spec']==spec and read(rec)['sha256']==[digest(p) for p in files]:
        update(id,'completed','持久化前缀与真值回执 SHA 核验通过',rec)
        return
    update(id,'running',f'生成新世界 {k} 的物理输入',pid=os.getpid())
    w=PairedWorld(k,cohort,splitmap[split])
    meta=dict(physics=signature(w.positions),families=[signature(a) for a in w.references],shared=w.shared,wind=signature(w.wind),noise=signature(w.noise),shadows=signature(w.shadows))
    from panel_types import Geometry
    geom=[Geometry(w.times,w.positions[u],w.velocities[u]) for u in range(16)]
    hist=[[] for _ in range(16)]
    keys=[hashlib.sha256(b'').hexdigest()]*16
    rows=[]; labels=[]
    events=list(stream(k))
    for i,(uid,t) in enumerate(events):
        o=w.observe(uid,t)
        h=hist[uid]
        h.append(o)
        keys[uid]=history_digest(keys[uid],o)
        c,width=native.forward(h)
        rows.append((uid,o,keys[uid],c,width))
        if t+10<=180:
            truth=np.stack([np.interp(t+PROBES,w.times,v) for v in w.positions[uid].T],axis=-1)
            label={}
            if len(h) in (1,2,3,4,6,8,12,24,40):
                for age in (.5,1.,2.,3.,5.,8.,10.):
                    for extra in (0.,2.):
                        if age+extra<=10:
                            v=geom[uid].label(t,t+age+extra,w.detour_windows[uid])
                            label[age,extra]='no_reusable_path' if v=='first_pass' and w.groups[uid]=='no_reusable_path' else v
            labels.append((lifespan(c,truth),label,w.groups[uid]))
        else:labels.append(None)
        if i%32==0:update(id,'running',f'{k} {cohort} 已前向 {i+1}/{len(events)}',pid=os.getpid())
    for p,data in zip(files,[rows,labels]):write(p,pickle.dumps(data,protocol=5))
    receipt=dict(spec=spec,seed=k,cohort=cohort,split=split,count=len(rows),sha256=[digest(p) for p in files],seconds=time.monotonic()-start,**meta)
    put(rec,receipt)
    update(id,'completed',f"{k} · {len(rows)} 个真实付费前缀，已落盘校验",rec)

splitmap={'dev':'development','fit':'fitting','cal':'calibration','confirm':'confirmation'}
def init_parent():
    global identity
    sys.path.append(str(LEGACY))
    sys.path.insert(0,str(G1/'source/g1-original-20261127/independent'))
    import panel_types
    from train_chronos_long import context
    from refine.models import forecast
    native.net=native.model()
    identity=hashlib.sha256(json.dumps([read(ROOT/'manifest.json')['assets'],*[digest(Path(__file__).with_name(f)) for f in ('native_regression.py','scenes.py','prefix_batch.py')]],sort_keys=True).encode()).hexdigest()

def batch(jobs):
    with ProcessPoolExecutor(min(48,len(jobs)),mp_context=mp.get_context('fork'),initializer=pin_worker) as pool:
        tasks={pool.submit(make,j):j for j in jobs}
        for task in as_completed(tasks):
            j=tasks[task]
            try:task.result()
            except Exception as e:
                update(f'{j[0]}-{j[1]:02d}-{j[2]}','blocked',repr(e))
                raise

def main():
    guard=(ROOT/'queue/prefix.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(ROOT/'receipts/native-acceptance.json')['ledger_exact']
    assert read(ROOT/'receipts/S02.json')['passed']
    assert (ROOT/'receipts/mechanisms.json').is_file()
    init_parent()
    # Start with a balanced wave containing young fit, calibration and development pairs.
    jobs=[(s,i,c) for i in range(32) for s in ('dev','fit','cal') if i<SEEDS[s][1] for c in ('R16','M8')]
    put(ROOT/'queue/supervisor.json',dict(pid=os.getpid(),stage='拟合、校准与开发的付费前缀',jobs=len(jobs),workers=48))
    batch(jobs)
    put(ROOT/'receipts/prefix-batch.json',dict(worlds=len(jobs),identity=identity))
if __name__=='__main__':main()
