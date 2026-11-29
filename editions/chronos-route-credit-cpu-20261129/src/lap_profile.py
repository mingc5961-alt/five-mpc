import sys,pickle,numpy as np
sys.path.insert(0,'/data/chen/chronos_dual/src')
from settings import *
from signals import unit
rows=pickle.loads((ROOT/'prefixes/legacy-1400/paid.pkl').read_bytes())
def estimate(inner,outer,sep):
 state=[[[],0,False,0,None] for _ in range(16)]
 for u,o,*_ in rows:
  a,next_,out,n,prev=state[u]
  if prev is None:state[u][-1]=o;continue
  v=(o.position-prev.position)/(o.t-prev.t);h=unit(v)
  if np.linalg.norm(v)>=.5:
   if len(a)<3:
    if all(np.linalg.norm(o.position-p)>sep for p,d in a):
     a.append((o.position,h));out=len(a)==3
   else:
    p,d=a[next_];dist=np.linalg.norm(o.position-p)
    if dist>outer:out=True
    if out and dist<=inner and h@d>=np.cos(np.pi/6):
     if next_==0:n+=1
     next_=(next_+1)%3;out=False
  state[u]=[a,next_,out,n,o]
 return [e[3] for e in state]
for par in [(10,20,40),(6,12,18),(5,10,15),(6,12,15),(8,14,18)]:
 print(par,estimate(*par))
