"""Evaluator for 180 s paired forecast panels. All inputs are already prefix-aligned.

The true lifetime and issued deadline are distinct: the former sees future truth,
the latter uses only the issued center and native angular half-widths. Both are
capped at 10 s, with a 20 ms grid and a 32 by 32 half-wavelength UPA (3 dB).
"""
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'twinpilot_geo'))
from pilot_truth import GRID, PROBES, angles, array_gain
from routeclock.radio import Radio

PAIR=(32,32)
AGES=(2,3,5)
# Equispaced on a log2 scale; set before looking at calibration or confirmation.
FACTORS=2.0**(np.arange(-8,9)/2)
# Every grid point after the final forecast knot equals that final knot.
LOWER=np.minimum(np.arange(501)//25,len(GRID)-2)
FRACTION=((np.arange(501)-LOWER*25)/25)[None,:,None]


def _dense(x):
    return x[:,LOWER,:]+FRACTION*(x[:,LOWER+1,:]-x[:,LOWER,:])


def _lifetimes(losses):
    crossed=losses>3
    index=np.maximum(crossed.argmax(axis=1)-1,0)
    return np.where(crossed.any(axis=1),PROBES[index],PROBES[-1])


def _check_center(centers):
    c=np.asarray(centers,dtype=float)
    if c.ndim!=3 or c.shape[1:]!=(21,3) or len(c)==0 or not np.isfinite(c).all():
        raise ValueError('centers must contain finite 21x3 forecast paths')
    return c


def geometry(centers,truth):
    """Each key gives one 1D vector, one result per forecast issuance."""
    c=_check_center(centers)
    t=np.asarray(truth,dtype=float)
    if t.shape!=(len(c),501,3) or not np.isfinite(t).all():
        raise ValueError('truth must contain complete 0..10 s referenced 501x3 paths')
    p=_dense(c)
    loss=10*np.log10(np.prod(PAIR)/array_gain(angles(p),angles(t),PAIR))
    life=_lifetimes(loss)
    ix=np.array(AGES)*50
    forecast=p[:,ix]; actual=t[:,ix]
    pos=np.linalg.norm(forecast-actual,axis=-1)
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(forecast,actual),axis=-1),
                                 np.sum(forecast*actual,axis=-1)))
    db=loss[:,ix]
    good=100.*(db<=3)
    result={'life_s':life}
    for metric,array in [('position_m',pos),('angle_deg',angle),('loss_db',db),('beam_pass_pct',good)]:
        for j,h in enumerate(AGES):
            result[f'{metric}_{h}s']=array[:,j]
        result[metric]=array.mean(axis=1)
    for h in AGES:
        result[f'survived_{h}s_pct']=100.*(life>=h)
    return result


def _tube_inputs(centers,widths):
    c=_check_center(centers)
    w=np.asarray(widths,dtype=float)
    if w.shape!=(len(c),len(GRID),2) or not np.isfinite(w).all() or np.any(w<0):
        raise ValueError('angular half-widths must be finite nonnegative radians on the 21-point grid')
    return angles(_dense(c)).reshape(-1,2),_dense(w).reshape(-1,2)


def _issued_inputs(prepared,factor):
    a,w=prepared
    if not np.isfinite(factor) or factor<=0:raise ValueError('factor must be finite and positive')
    # Published Radio.worst_losses is independent of the Radio instance's state.
    bounded=Radio.worst_losses(None,a,w*factor,PAIR).reshape(-1,len(PROBES))
    return _lifetimes(bounded)


def issued(centers,widths,factor):
    """Worst-case UPA loss within the native angular tube, rescaled by a fixed factor."""
    return _issued_inputs(_tube_inputs(centers,widths),factor)


def _decision(life,hold):
    unsafe=np.maximum(hold-life,0.)
    missed=np.maximum(life-hold,0.)
    return {'issued_s':hold,'unsafe_s':unsafe,'missed_s':missed,'deadline_mae_s':unsafe+missed,
            'loss9_s':9*unsafe+missed,'unsafe_issues_pct':100.*(unsafe>0)}


def calibration_grid(cal_sets,factors=FACTORS):
    """Equally weighted means over worlds. Rows contain per-scalar diagnostics."""
    prep=[(_tube_inputs(c,w),geometry(c,t)['life_s']) for c,w,t in cal_sets]
    if len(prep)==0:raise ValueError('no calibration worlds')
    rows=[]
    for f in factors:
        d=[_decision(l,_issued_inputs(a,float(f))) for a,l in prep]
        rows.append({'factor':float(f),**{k:float(np.mean([v[k].mean() for v in d])) for k in d[0]}})
    return rows


def choose_factor(cal_sets,factors=FACTORS):
    """One frozen factor. Ties: smallest overrun, then closest to 1, then larger factor."""
    grid=calibration_grid(cal_sets,factors)
    return min(grid,key=lambda r:(r['loss9_s'],r['unsafe_s'],abs(np.log2(r['factor'])),-r['factor']))['factor']


def event_metrics(centers,widths,truth,factor):
    scores=geometry(centers,truth)
    scores.update(_decision(scores['life_s'],issued(centers,widths,factor)))
    return scores


def world_metrics(events):
    if 'position_m' not in events or not len(events['position_m']):raise ValueError('empty panel')
    n=len(events['position_m'])
    for key,v in events.items():
        if np.shape(v)!=(n,) or not np.isfinite(v).all():raise ValueError('invalid event metric '+key)
    out={k:float(np.mean(v)) for k,v in events.items()}
    for key in ('position_m','angle_deg','loss_db'):
        vals=np.concatenate([events[f'{key}_{age}s'] for age in AGES])
        out['p90_'+key]=float(np.quantile(vals,.9))
        for h in AGES:out[f'p90_{key}_{h}s']=float(np.quantile(events[f'{key}_{h}s'],.9))
    return out
