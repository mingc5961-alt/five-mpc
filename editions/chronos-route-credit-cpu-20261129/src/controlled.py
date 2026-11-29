from scenes import *
from prefix_batch import stream,history_digest
from settings import *
from signals import lifespan,PROBES
import native_regression as native
import pickle
class Circuit(World):
    def __init__(self,k,tempo,split):
        cfg=config();pars=cfg['data']['route_parameters']
        pars.update(nominal_traversal_s=[27,37],ellipse_semiaxes_m=[16,24],
            global_speed_multiplier=[1.,1.] if tempo=='constant' else [.8,1.2])
        ns='chronos_route_credit_cpu_v3/'+split
        super().__init__(cfg,ns,k,groups=[GROUPS[1]]*16,shape='ellipse')
        ph=np.exp(-self.dt/cfg['radio']['shadow_correlation_s'])
        for u in range(16):
            self.noise[u]=rng_for(ns+'/noise',k,u).normal(size=(len(self.times),4))
            sh=rng_for(ns+'/shadow',k,u).normal(size=len(self.times))*cfg['radio']['shadow_std_db']
            for j in range(1,len(sh)):sh[j]=ph*sh[j-1]+np.sqrt(1-ph*ph)*sh[j]
            self.shadows[u]=sh

def prepare(job):
    k,tempo,split,tag=job
    from prefix_batch import splitmap
    from panels import ROOT,write,put
    from panel_types import Geometry
    dst=ROOT/'prefixes'/tag
    if (dst/'receipt.json').is_file():return
    w=Circuit(k,tempo,split)
    geom=[Geometry(w.times,w.positions[u],w.velocities[u]) for u in range(16)]
    hist=[[] for _ in range(16)];keys=[hashlib.sha256(b'').hexdigest()]*16
    rows=[];labels=[]
    for u,t in stream(k):
        o=w.observe(u,t);h=hist[u];h.append(o);keys[u]=history_digest(keys[u],o)
        c,ww=native.forward(h);rows.append((u,o,keys[u],c,ww))
        if t+10>180:labels.append(None);continue
        y=np.stack([np.interp(t+PROBES,w.times,col) for col in w.positions[u].T],-1)
        strata={}
        if len(h) in (1,2,3,4,6,8,12,24,40):
            for a in (.5,1,2,3,5,8,10):
                for j in (0,2):
                    if a+j<=10:strata[a,j]=geom[u].label(t,t+a+j)
        labels.append((lifespan(c,y),strata,w.groups[u]))
    for f,data in [('paid.pkl',rows),('evaluation.pkl',labels)]:write(dst/f,pickle.dumps(data,protocol=5))
    put(dst/'receipt.json',dict(spec=digest(Path(__file__)),physics=signature(w.positions),families=[signature(v) for v in w.references],noise=signature(w.noise),shadow=signature(w.shadows),world=k,tempo=tempo))
