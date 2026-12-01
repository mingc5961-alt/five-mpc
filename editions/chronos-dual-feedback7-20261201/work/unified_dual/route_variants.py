"""Single-aircraft dual-window center arms with frozen paid feedback and matched ablations."""
from pathlib import Path
import sys
import numpy as np

WORK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(WORK/'three_role'),str(WORK/'history_three_role'),str(WORK/'phase_match')]
from center_router import MAIN_FEEDBACK_MODE, route_centers
from dual_router import apply_authorized_long
from local_ablation import local_variants


def select_dual(t,xyz,native,short_external,long_external,local,*,feedback_mode=MAIN_FEEDBACK_MODE,**router_options):
    """The short proposal is logged and verified even when the long one was issued."""
    short,diag=route_centers(t,xyz,native,short_external,local,feedback_mode=feedback_mode,**router_options)
    choice=diag['choice']
    return apply_authorized_long(short,choice,native,local,short_external,long_external),choice


def role_arms(t,xyz,native,local,external7,external40,plain7,plain40,legacy_full,*,feedback_mode=MAIN_FEEDBACK_MODE):
    """Evaluate all arms on one chronological paid trajectory. Forecast arrays are Nx21x3."""
    variants,_=local_variants(t,xyz,native)
    np.testing.assert_allclose(variants['time_visit'],local,atol=1e-10,rtol=0)
    s7,diag7=route_centers(t,xyz,native,external7,local,feedback_mode=feedback_mode)
    s40,diag40=route_centers(t,xyz,native,external40,local,feedback_mode=feedback_mode)
    dual=apply_authorized_long(s7,diag7['choice'],native,local,external7,external40)
    early=(np.arange(len(t))<9)
    paths=dict(native=native,external7=external7,external40=external40,local=local,legacy_full=legacy_full,
               single7=s7,single40=s40,dual=dual,external7_nophase=plain7,
               hard9=np.where(early[:,None,None],plain7,local))
    choice={k:np.full(len(t),k) for k in paths}
    choice.update(single7=diag7['choice'],single40=diag40['choice'],dual=diag7['choice'],
                  hard9=np.where(early,'external','local'))
    for name,short,long,loc,opt in (
            ('dual_no_external',external7,external40,local,{'external_enabled':False}),
            ('dual_no_local',external7,external40,local,{'local_enabled':False}),
            ('dual_no_veto',external7,external40,local,{'preserve_native':False}),
            ('dual_no_phase',plain7,plain40,local,{}),
            ('dual_no_temporal',external7,external40,variants['visit'],{}),
            ('dual_no_revisit',external7,external40,variants['temporal'],{})):
        paths[name],choice[name]=select_dual(t,xyz,native,short,long,loc,feedback_mode=feedback_mode,**opt)
    for v in paths.values():
        np.testing.assert_allclose(v[:,0],xyz,rtol=0,atol=1.e-10)
    return paths,choice
