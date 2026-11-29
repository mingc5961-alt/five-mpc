"""Independent trajectory archive and reproducible throughput trials."""
from settings import *
from scenes import config
from flight_motion import FlightMotion
from routeclock.world import GROUPS, rng_for
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import io
import resource
import time
import numpy as np

FOLDER=ROOT/'bank'
VERSION='v3-geometry-and-sortie-1'
def flight(i):
    # In each group of four, three regular sorties cycle across all 384 fixed templates.
    block,slot=divmod(i,4)
    regular=slot<3
    sequence=block*3+slot
    template=sequence%384 if regular else 384+block
    g=GROUPS[(sequence//384+template)%5] if regular else GROUPS[5]
    def rng(name,k):return rng_for(VERSION+'/'+name,k)
    w=FlightMotion()
    w.cfg=config()
    w.dt=w.cfg['simulation']['truth_step_s']
    w.times=np.arange(0,180+w.dt/2,w.dt)
    for attr in ('detour_windows','positions','velocities','accelerations','progress','references'):
        setattr(w,attr,[])
    pars=w.cfg['data']['route_parameters']
    ph=np.exp(-w.dt/pars['common_wind_corr_s'])
    wind=rng('wind',i).normal(size=(len(w.times),3))
    wind[0]=0
    amplitude=pars['common_wind_accel_std_m_s2']*np.sqrt(1-ph*ph)
    for j in range(1,len(wind)):wind[j]=ph*wind[j-1]+amplitude*wind[j]
    w.generate(rng('geometry',template),rng('motion',i),g,wind,('ellipse','figure8','scan','polygon')[template%4])
    return template,g,w

def produce(job):
    i,save=job
    start=time.process_time()
    template,g,w=flight(i)
    route=w.positions[0].astype('<f4')
    family=signature(w.references[0])
    buf=io.BytesIO()
    np.save(buf,route,allow_pickle=False)
    data=buf.getvalue()
    h=hashlib.sha256(data).hexdigest()
    if save:
        write(FOLDER/f'flights/{i:05d}.npy',data)
    return dict(sortie=i,template=template,group=g,family=family,sha256=h,bytes=len(data),cpu_s=time.process_time()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def parallel(ids,n,save,stage):
    from native_regression import pin_worker
    t=time.monotonic()
    rows=[]
    with ProcessPoolExecutor(n,mp_context=mp.get_context('fork'),initializer=pin_worker) as pool:
        futures=[pool.submit(produce,(i,save)) for i in ids]
        for f in as_completed(futures):
            rows.append(f.result())
            if len(rows)%8==0 or len(rows)==len(ids):
                put(ROOT/'queue/bank-progress.json',dict(stage=stage,workers=n,done=len(rows),total=len(ids),wall_s=time.monotonic()-t,pid=os.getpid()))
    elapsed=time.monotonic()-t
    return sorted(rows,key=lambda r:r['sortie']),dict(workers=n,sorties=len(ids),wall_s=elapsed,cpu_s=sum(r['cpu_s'] for r in rows),worker_peak_KiB=max(r['maxrss_KiB'] for r in rows),rate=len(rows)/elapsed,written_bytes=sum(r['bytes'] for r in rows) if save else 0)

def main():
    stats=[]
    refs=None
    for n in [8,16,32,48]:
        rows,s=parallel(range(48),n,False,'并发压测')
        hs=[r['sha256'] for r in rows]
        if refs is not None:assert refs==hs
        refs=hs
        stats.append(s)
        put(ROOT/'receipts/bank-profile.json',stats)
    rows,s=parallel(range(1024),48,True,'1024 航次开发库')
    assert len(set(r['sha256'] for r in rows))==1024
    families={}
    for r in rows:
        assert families.setdefault(r['template'],r['family'])==r['family']
    assert len(families)==640
    put(FOLDER/'manifest.json',dict(version=VERSION,source_sha=digest(Path(__file__).with_name('flight_motion.py')),split='archive-development',dt=config()['simulation']['truth_step_s'],units='station-relative metres, seconds',anchor_seconds=list(range(10,171,2)),flights=rows))
    put(ROOT/'receipts/bank-1024.json',dict(**s,regular=768,random=256,regular_templates=384,max_windows=1024*81,manifest_sha=digest(FOLDER/'manifest.json')))
if __name__=='__main__':main()
