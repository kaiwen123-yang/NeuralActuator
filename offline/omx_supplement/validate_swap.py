"""Independent CLI cross-check of the +X temperature swap, using fresh noncanonical CSV copies."""
import sys,os,subprocess,csv,json,hashlib,fcntl
from pathlib import Path
import numpy as np
import yaml
from force_only_21 import SPEC,sha,REV
S,X,A,R=[Path(os.environ[k]) for k in ('S','X','A','R1')]
def main():
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=S,text=True).strip()==REV
    subprocess.run(['git','diff','--exit-code','HEAD','--','.'],cwd=S,check=True)
    cfg=S/'configs/force_sensor.yaml'
    _,_,name,h,csha=SPEC['force_sensor'];assert sha(cfg)==csha and sha(S/'checkpoints'/name)==h
    tasks=yaml.safe_load(cfg.read_text())['test_datasets']
    folder=X/'temp_cli_check';folder.mkdir(exist_ok=False)
    checks=[]
    for task,donor in [('force_x_plus','force_x_plus_ref'),('force_x_plus_ref','force_x_plus')]:
        def get(n):
            with (S/tasks[n]).open(newline='') as f:return list(csv.DictReader(f))
        orig=get(task);td=get(donor);assert len(orig)==len(td)
        data=folder/(task+'.csv')
        keys={f'temp{i}' for i in range(1,6)}
        with data.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(orig[0]));w.writeheader()
            for a,b in zip(orig,td):
                w.writerow({**a,**{k:b[k] for k in keys}})
        with data.open(newline='') as f:
            saved=list(csv.DictReader(f))
            assert all(all(v==(b[k] if k in keys else a[k]) for k,v in r.items()) for r,a,b in zip(saved,orig,td))
        npz=folder/(task+'.npz')
        with (folder/(task+'.log')).open('x') as stream:
            subprocess.run([sys.executable,'-B','infer_actuator.py','--robot','omx','--checkpoint','checkpoints/'+name,
                        '--config','configs/force_sensor.yaml','--csv',str(data),'--force_only','--out',str(npz)],
                       cwd=S,check=True,stdout=stream,stderr=subprocess.STDOUT)
        with np.load(npz,allow_pickle=False) as d,np.load(X/'sensitivity_final'/(task+'.npz'),allow_pickle=False) as s:
            delta=abs(d['gate']-s['temperature_gate'])
            np.testing.assert_allclose(delta,0,atol=1e-5)
            checks.append(dict(task=task,donor=donor,frames=len(delta),opened=int((d['gate']>.5).sum()),changed_fields=sorted(keys),
                            gate_max_abs_difference=float(delta.max()),csv_sha256=sha(data),npz_sha256=sha(npz)))
    (A/'evidence/temperature_cli.json').write_text(json.dumps(checks,indent=2)+'\n');print(checks)
if __name__=='__main__':
    with (R/'.single-gpu-lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
