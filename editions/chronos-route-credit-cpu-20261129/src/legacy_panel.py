"""Published E1 baselines with read-only inputs and no historical output root."""
from settings import *
import numpy as np
import pickle
import ast
from types import SimpleNamespace
from functools import lru_cache
from routeclock.geometry import angles
from routeclock.radio import Radio
from scenes import config
from signals import GRID
HT=np.array([.5,1,2,3,5,8,10])
pf=SimpleNamespace(GRID=GRID,angle=angles,difference=lambda a,b:(a-b+np.pi)%(2*np.pi)-np.pi)
EMPTY=hashlib.sha256(b'').hexdigest()
sha=lambda x:hashlib.sha256(x).hexdigest()
def obsbytes(o):return b''.join(np.asarray(v,dtype='<f8').tobytes() for v in ([o.t],o.position,o.covariance))
ARMS=('C-native','GEO','C-cal','TIME','ROUTE','SHUFFLE')
def load_defs(src,names):
    tree=ast.parse(src.read_bytes(),str(src))
    tree.body=[node for node in tree.body if getattr(node,'name',None) in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,str(src),'exec'),globals())
load_defs(ED/'code/chronos_route_heads.py',('obsfull','digest','interp','direction','segment','Memory','features','inherited','admitted','geo','issued'))
load_defs(G1/'source/g1-server-handoff/science/paid_full.py',('raw',))
@lru_cache
def bundle(arm):return pickle.loads((ED/f'E1/calibration/{arm}.pkl').read_bytes())
@lru_cache
def get_native():return np.asarray(read(ED/'manifest.json')['factors'])
class Baselines:
    def __init__(self):
        self.mem=[Memory() for _ in range(16)]
        self.radio=Radio(config())
    def arrive(self,u,o,c,width,eligible=True):
        m=self.mem[u];m.on_paid_fix(o);q=m.query();m.issue(c)
        if not eligible:return {}
        result={'C-native':admitted(self.radio,c,width,get_native(),.75)}
        result['GEO']=geo(c,m.h,result['C-native'])
        for arm in ARMS[2:]:
            act=inherited(arm,q)
            if act not in result:result[act]=admitted(self.radio,c,*issued(arm,m,width,q,False)[:2],.75)
            result[arm]=result[act]
        return result
