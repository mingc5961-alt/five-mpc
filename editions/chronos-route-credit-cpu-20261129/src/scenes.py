"""Use the published motion dynamics. Cohorts share named physical disturbances."""
from settings import ED, ROOT, put, read, signature
from routeclock.world import GROUPS, World, rng_for
from routeclock.config import load_config
import hashlib
import numpy as np

def config():
    cfg = load_config()
    cfg['simulation'].update(warmup_s=0,service_s=180,sensing_budget=3/180)
    return cfg

def legacy_world():
    k = 1400
    inds = np.random.default_rng(np.random.SeedSequence([20261127,k])).permutation(np.repeat(np.arange(6),[3,1,1,1,3,7]))
    w = World(config(),'g1_icc_server_v1/main/development',k,groups=[GROUPS[i] for i in inds])
    h = hashlib.sha256()
    for obj in (w.positions,w.noise,w.shadows):
        h.update(np.ascontiguousarray(obj))
    assert h.hexdigest() == read(ED/'audits/smoke.json')['physics']
    return w

class PairedWorld(World):
    def __init__(self, k, cohort, split):
        self.cfg = config()
        self.namespace = 'chronos_route_credit_cpu_v3/'+split
        self.mission = k
        sim = self.cfg['simulation']
        self.n = 16
        self.dt = sim['truth_step_s']
        self.duration = sim['service_s']+11
        self.times = np.arange(0,self.duration+self.dt/2,self.dt)
        pars = self.cfg['data']['route_parameters']
        root = self.cfg['seeds']['data_root']
        def stream(name,i=0):
            return rng_for(self.namespace+'/'+name,k,i,root)
        users = stream('assignment').permutation(16)
        self.shared = users[:8].tolist()
        classes = np.repeat(np.arange(5),[1,2,2,2,1])
        indices = np.empty(16,int)
        indices[users[:8]] = classes
        indices[users[8:]] = classes if cohort=='R16' else 5
        self.groups = [GROUPS[i] for i in indices]
        self.wind = np.zeros((len(self.times),3))
        phi = np.exp(-self.dt/pars['common_wind_corr_s'])
        increments = stream('wind').normal(size=(len(self.times)-1,3))
        for i,d in enumerate(increments):
            self.wind[i+1]=phi*self.wind[i]+pars['common_wind_accel_std_m_s2']*np.sqrt(1-phi*phi)*d
        for name in ('positions','velocities','accelerations','references','progress','noise','shadows','detour_windows'):
            setattr(self,name,[])
        for i,g in enumerate(self.groups):
            self._generate(stream('motion',i),g,self.wind,None)
            self.noise.append(stream('measurement',i).normal(size=(len(self.times),4)))
            r=self.cfg['radio']
            ph=np.exp(-self.dt/r['shadow_correlation_s'])
            sh=stream('shadow',i).normal(size=len(self.times))*r['shadow_std_db']
            for j in range(1,len(sh)):
                sh[j]=ph*sh[j-1]+np.sqrt(1-ph*ph)*sh[j]
            self.shadows.append(sh)
        self.positions=np.asarray(self.positions)
        self.velocities=np.asarray(self.velocities)
        self.accelerations=np.asarray(self.accelerations)

def audit_pair(k):
    pair=[PairedWorld(k,c,'development') for c in ('R16','M8')]
    rows=[]
    for w in pair:
        rows.append(dict(groups=w.groups,shared=w.shared,wind=signature(w.wind),noise=signature(w.noise),
            shadow=signature(w.shadows),common_tracks=[signature(w.positions[i]) for i in w.shared],
            physics=signature(w.positions),family=[signature(x) for x in w.references],
            init=signature([w.observe(i,0).raw for i in w.shared])))
    for key in ('shared','wind','noise','shadow','common_tracks','init'):
        assert rows[0][key]==rows[1][key],key
    p=read(ROOT/'handoff/protocol.json')
    for row,(cohort,counts) in zip(rows,p['scene']['cohorts'].items(),strict=True):
        assert [row['groups'].count(g) for g in GROUPS]==counts
    assert rows[0]['physics']!=rows[1]['physics']
    return dict(seed=k,cohorts=dict(zip(('R16','M8'),rows)),passed=True)

if __name__=='__main__':
    put(ROOT/'receipts/S02.json',audit_pair(780000))
