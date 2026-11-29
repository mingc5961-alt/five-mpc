"""Motion equations from the pinned World._generate, with geometry and sortie random streams separated."""
from routeclock.world import GROUPS
from routeclock.geometry import clip_norm, unit
import numpy as np

class FlightMotion:
    def generate(self,geometry_rng,sortie_rng,g,wind,shape):
        r=geometry_rng
        pars=self.cfg['data']['route_parameters']; theta=np.deg2rad(r.uniform(*pars['initial_azimuth_deg'])); radius=r.uniform(*pars['initial_horizontal_range_m'])
        center=np.array([radius*np.cos(theta),radius*np.sin(theta),r.uniform(*pars['initial_altitude_m'])])
        phase=np.linspace(0,2*np.pi,1201)
        a,b=r.uniform(*pars['ellipse_semiaxes_m'],size=2); kind=shape or r.choice(['ellipse','figure8','scan'])
        if kind=='figure8':
            a,b=r.uniform(*pars['figure8_half_m'],size=2);curve=np.c_[a*np.sin(phase), b*np.sin(2*phase)/2, r.uniform(*pars['vertical_amplitude_m'])*np.sin(phase)]
        elif kind=='scan':
            a=r.uniform(*pars['scan_long_half_m']);b=r.uniform(*pars['scan_transverse_half_m'])
            vertices=np.array([[-a,-b],[a,-b],[a,-b/3],[-a,-b/3],[-a,b/3],[a,b/3],[a,b],[-a,b],[-a,-b]])
            lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(vertices,axis=0),axis=1))]
            ar=np.linspace(0,lengths[-1],len(phase)); curve=np.c_[np.interp(ar,lengths,vertices[:,0]),np.interp(ar,lengths,vertices[:,1]),np.zeros(len(ar))]
        elif kind=='polygon':
            v=r.uniform(-1,1,(7,2))*[a,b]; v=v[np.argsort(np.arctan2(v[:,1],v[:,0]))]; v=np.vstack([v,v[0]])
            lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))]; ar=np.linspace(0,lengths[-1],len(phase))
            curve=np.c_[np.interp(ar,lengths,v[:,0]),np.interp(ar,lengths,v[:,1]),np.zeros(len(ar))]
        else: curve=np.c_[a*np.cos(phase),b*np.sin(phase),r.uniform(*pars['vertical_amplitude_m'])*np.sin(2*phase)]
        rot=r.uniform(0,2*np.pi); R=np.array([[np.cos(rot),-np.sin(rot),0],[np.sin(rot),np.cos(rot),0],[0,0,1]])
        curve=curve@R.T+center; ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]; length=ss[-1]
        r=sortie_rng
        def at(s): return np.array([np.interp(s%length,ss,curve[:,j]) for j in range(3)])
        nom=length/r.uniform(*pars['nominal_traversal_s']); s=r.uniform(0,length); lap=-1; stop_until=-1; done_stops=set(); det=None
        p=np.zeros((len(self.times),3)); v=p.copy(); acc=p.copy(); prog=np.zeros(len(p)); p[0]=at(s)
        target=center+r.normal(size=3)*15; next_target=0; maneuver=np.zeros(3); nonperiodic_speed=r.uniform(*pars['nonperiodic_speed_m_s'])
        windows=[];self.detour_windows.append(windows)
        for k,t in enumerate(self.times[:-1]):
            new_lap=int(s//length)
            if new_lap!=lap:
                lap=new_lap; glob=1 if g==GROUPS[0] else r.uniform(*pars['global_speed_multiplier'])
                mult=r.uniform(*pars['segment_speed_multiplier'],size=int(r.integers(pars['segment_count'][0],pars['segment_count'][1]+1))) if g in GROUPS[2:5] else np.ones(1)
                stops=np.sort(r.uniform(0,length,r.poisson(pars['stop_count_per_traversal_poisson']))) if g==GROUPS[3] else np.array([])
                done_stops=set(); det=None
                if g==GROUPS[4] and r.random()<pars['detour_probability_per_traversal']:det=(r.uniform(0,length),r.uniform(*pars['detour_duration_s']),r.uniform(*pars['detour_amplitude_m'])*r.choice([-1,1]),None)
            frac=(s%length)/length; speed=nom*glob*mult[min(int(frac*len(mult)),len(mult)-1)]
            for si,sp in enumerate(stops):
                if si not in done_stops and s%length>=sp: done_stops.add(si); stop_until=t+r.uniform(*pars['stop_duration_s'])
            if t<stop_until: speed=0
            if g==GROUPS[5]:
                if t>=next_target:
                    radius=pars['nonperiodic_target_region_radius_m'];target=center+np.r_[r.uniform(-radius,radius,2),r.uniform(-12,12)]; next_target=t+r.uniform(*pars['nonperiodic_target_refresh_s'])
                desired=unit(target-p[k])*min(nonperiodic_speed,np.linalg.norm(target-p[k]))
            else:
                tangent=unit(at(s+.2)-at(s)); goal=at(s)
                if det is not None:
                    start,dur,amp,start_t=det
                    if start_t is None and s%length>=start:
                        start_t=t; det=(start,dur,amp,start_t); windows.append((float(t),float(t+dur)))
                    if start_t is not None:
                        u=(t-start_t)/dur
                        if 0<=u<=1: goal+=amp*64*u**3*(1-u)**3*unit(np.cross([0,0,1],tangent))
                desired=speed*tangent+1.2*(goal-p[k])
            phi=np.exp(-self.dt/pars['random_accel_corr_s']);maneuver=phi*maneuver+pars['random_accel_std_m_s2']*np.sqrt(1-phi*phi)*r.normal(size=3)
            disturbance=maneuver if g==GROUPS[5] else np.zeros(3)
            vmax=self.cfg['data']['max_speed_m_s'];amax=self.cfg['data']['max_acceleration_m_s2'];jmax=self.cfg['data']['max_jerk_m_s3']
            desired=clip_norm(desired,vmax)
            requested=clip_norm((desired-v[k])/0.7+wind[k]+disturbance,amax)
            aa=acc[k]+clip_norm(requested-acc[k],jmax*self.dt); aa=clip_norm(aa,amax)
            vv=v[k]+aa*self.dt
            if np.linalg.norm(vv)>vmax: vv=clip_norm(vv,vmax); aa=(vv-v[k])/self.dt
            v[k+1]=vv; acc[k+1]=aa; p[k+1]=p[k]+(v[k]+vv)*self.dt/2
            prog[k]=s; s+=speed*self.dt if g!=GROUPS[5] else np.linalg.norm(vv)*self.dt
        prog[-1]=s
        self.positions.append(p); self.velocities.append(v); self.accelerations.append(acc)
        self.references.append(curve); self.progress.append(prog)

