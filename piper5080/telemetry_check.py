"""Training-only signal audit: actuator-side vs position-derived velocity, no learned fit."""
from pathlib import Path
import numpy as np
from recordings import DS,HERE,CONFIG,Split,dump,require


def audit():
    report={}
    for mode in CONFIG:
        data=Split(mode,'train')
        rows=[];position=[];g=[];width=[];currents=[]
        for r in data.items:
            with np.load(DS/'train'/r['id']/'nad17.npz',allow_pickle=False) as z:
                ok=z['valid']
                require(((z['current_i16'][ok]&65535)==z['current_u16'][ok]).all(),'signed current mismatch')
                currents.append(z['current_i16'][ok])
                position.append(z['position_counts'][ok]/1000.-z['q_rad'][ok])
                width.append(z['grip_width_m'][ok])
                g.append(r['feat'][ok,37]*2.)
                for a,b in r["segs"]:
                    if b-a<=10:continue
                    q=z['q_rad'][a:b]
                    v=z['motor_rad_s'][a:b]
                    dt=(z['t_ns'][a+10:b]-z['t_ns'][a:b-10])*1.e-9
                    require(np.allclose(dt,.17),'invalid grid')
                    dq=(q[10:]-q[:-10])/dt[:,None]
                    smooth=np.lib.stride_tricks.sliding_window_view(v[:-1],10,axis=0).mean(-1)
                    rows.append((dq,smooth))
        dq=np.vstack([k[0]for k in rows]);vel=np.vstack([k[1]for k in rows])
        pos=np.vstack(position); cur=np.vstack(currents)
        desc=[]
        for j in range(6):
            x,y=dq[:,j],vel[:,j]
            mask=abs(x)>.02
            desc.append(dict(axis=j+1,intervals=int(mask.sum()),
                sign_agreement=None if not mask.any() else float(np.mean((x[mask]*y[mask])>0)),
                velocity_ratio_ls=None if not mask.any() else float(x[mask]@y[mask]/(x[mask]@x[mask])),
                max_abs_position_difference_rad=float(np.abs(pos[:,j]).max()),
                current_counts_range=[int(cur[:,j].min()),int(cur[:,j].max())]))
        report[mode]=dict(axes=desc,actual_width_mm=np.percentile(np.concatenate(width)*1e3,[0,50,100]).round(4).tolist(),
                          commanded_width_mm=np.percentile(np.concatenate(g),[0,50,100]).round(4).tolist())
    dump(HERE.parent/'reports/piper5080-r2/signals.json',report)
    return report
if __name__=='__main__':
    for name,r in audit().items():print(name,r)
