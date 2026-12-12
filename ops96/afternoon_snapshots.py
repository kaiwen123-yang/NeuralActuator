"""Build isolated CPU replay inputs from the verified afternoon checkpoint copies."""
from common import *
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
from gradient_delta import delta
from s1_policy import SIX
data=ROOT/'gradient-audit-20261212/afternoon1'
data.mkdir(exist_ok=False)
write(data/'delta.json',[delta(c) for c in SIX])
from common import *
from s1_policy import SIX
import shutil,pickle,numpy as np
b=ROOT/'gradient-audit-20261212'
for row in read(b/'afternoon1/delta.json'):
 c=row['code'];path=b/'later'/c/row['latest_sha256']
 assert sha(path)==row['latest_sha256']
 ck=pickle.loads(path.read_bytes())
 def finite(x):
  if isinstance(x,dict) or hasattr(x,'items'):return all(finite(i) for i in x.values())
  if isinstance(x,(list,tuple)):return all(finite(i) for i in x)
  return np.isfinite(np.asarray(x)).all()
 assert finite(ck)
 meta=read(b/'frozen1'/c/'identity.json')
 folder=b/'afternoon1'/c
 folder.mkdir(parents=True,exist_ok=False)
 shutil.copyfile(path,folder/'last.pkl')
 meta.update(at=row['at'],epoch=row['to_epoch'],hashes={'last':sha(path)})
 write(folder/'identity.json',meta)
 print(c,meta['epoch'],list(ck.keys()))

from common import *
from s1_policy import SIX
from history import events
from gradient_delta import pos
import numpy as np, pickle, math
p=ROOT/'runs'/SIX['P1'];o=p/'code/NeuralActuator/outputs'
d=ROOT/'gradient-audit-20261212/afternoon1/P1'
ds=events(o/'logs_franka_lift_hold')
m=read(d/'identity.json')
keys={'best_train':'Loss/Train_Total','best_test':'Test/Max_deg','best_val':'Loss/Val_Total'}
xs=[i for i,x in ds.items() if 'Loss/Train_Total' in x]
epoch={r:min([i for i,x in ds.items() if t in x and math.isfinite(x[t])],key=lambda i:ds[i][t]) for r,t in keys.items()};epoch['last']=4400
rows=[]
def finite(x):
 if hasattr(x,'items'):return all(finite(i) for i in x.values())
 if isinstance(x,(tuple,list)):return all(finite(i) for i in x)
 return bool(np.isfinite(np.asarray(x)).all())
def raw(role):return o/('franka_lift_hold_params_'+role+'.pkl')
ref=pos(pickle.loads(raw('last').read_bytes())['params'])
for role,i in epoch.items():
 f=raw(role);h=sha(f)
 assert h==sha(next((o/'logs_franka_lift_hold').glob('run_*/'+role+'_params.pkl')))
 ck=pickle.loads(f.read_bytes())
 r=pos(ck['params']);scale=(ref*r).sum()/(ref*ref).sum()
 def lr(j):return 4e-5*((.01+.99*j/2000) if j<2000 else .1+.45*(1+math.cos(math.pi*min((j-2000)/4000,1.))))
 factors=np.r_[1.,np.cumprod([1-1e-4*lr(j) for j in range(4473)])]
 estimate=int(np.argmin(abs(factors/factors[4401]-scale)))
 error=abs(factors[estimate]/factors[4401]-scale)
 row=dict(role=role,epoch=i,at=datetime.fromtimestamp(f.stat().st_mtime,timezone(timedelta(hours=8))).isoformat(timespec='seconds'),sha256=h,finite=finite(ck),num_updates_est=estimate,residual=error,fields=sorted(ck.keys()))
 print(row);rows.append(row)
 if role!='last':
  (d/(role+'.pkl')).write_bytes(f.read_bytes())
  m['hashes'][role]=h
print('epoch count',max(xs),len(xs),ds[4470].get('Loss/Val_Total'),ds[4470].get('Loss/Train_Total'))
write(d/'mirrors.json',rows)
write(d/'identity-extra.json',m)
