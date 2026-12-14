"""Accept the exact 320-step S1 executable and observe its first real use via inotify.
Read-only after the one exclusive cache insertion. No signals or changes to training state.
"""
from common import *
import tempfile,shutil,fcntl,psutil,time,stat,select,re
from signals96 import Changes,MOVED,CLOSE
from accel_driver import BASE,OUT,LIVE
from fill_dispatch import pidfd
from cpu_cache import safe
from future_env import DIGEST,FREEZE
S1='S1-force_sensor-18xg3hei'
RUN=ROOT/'runs'/S1
BUILD=BASE/'S1-a5'
CACHE=ROOT/'backfill-mjx310/probes/S1-8dc03a8e6760/cache'
FEEDBACK=PUBLIC/'parallel/mixing-20261212/feedback.json'
record=OUT/'S1-320.json'
def guard():
    assert os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.flags.optimize==0
    m=read(STATE/'jobs/S1.json');p=psutil.Process(LIVE['S1']);env=p.environ()
    assert m['run_id']==S1 and m['status']=='training' and p.ppid()==read(RUN/'live.json')['pid']
    assert Path(p.cwd())==ROOT/m['training_path'] and not (RUN/'exit.json').exists()
    assert m['environment_sha256']==sha(FREEZE)==sha(RUN/'dependencies.txt')==DIGEST and m['mjx']==m['mujoco']=='3.10.0'
    assert env['XLA_CLIENT_MEM_FRACTION']=='0.28' and Path(env['JAX_COMPILATION_CACHE_DIR'])==CACHE
    assert m['upstream_commit']==REV and 'libmujoco.so.3.10.0' in Path('/proc',str(p.pid),'maps').read_text()
    source_ok(ROOT/m['training_path'])
    safe(CACHE);safe(BUILD/'cache')
    return m

def proof():
    m=guard();build=read(BUILD/'build/result.json');recheck=read(BUILD/'recheck/result.json')
    assert build['verified_reloads'] is False and recheck['verified_reloads'] is True
    for x in [build,recheck]:
        assert x['training_updates']==0 and x['code']=='S1' and x['source']==REV
        assert x['trainer_sha256']==sha(ROOT/m['training_path']/'train_actuator_diffsim.py')
        assert x['config_sha256']==sha(RUN/'original.yaml')==m['config_sha256'] and x['dataset_sha256']==m['dataset_sha256']
        assert [v['window'] for v in x['records']]==[128,256,320] and all(v['batch']==32 for v in x['records'])
    assert [v['hit'] for v in build['records']]==[True,True,False]
    a,b=[read(BUILD/(k+'-exit.json')) for k in ('build','recheck')]
    for x in (a,b):
        assert x['exit_code']==0 and not x['peers_changed'] and x['free_min_mib']>=12000 and x['peak_mib']<=2200
        assert x['tool']==sha(BASE/'accel_compile.py')
        assert not any(z in (BUILD/(x['stage']+'.log')).read_text(errors='replace') for z in ('RESOURCE_EXHAUSTED','out of memory',"Can't reduce memory use below"))
    for one,two in zip(build['records'],recheck['records'],strict=True):
        assert two['hit'] and all(one[k]==two[k] for k in ['cache_file','sha256','temp_bytes','bytes'])
        src=BUILD/'cache'/one['cache_file']
        assert src.resolve()==src and src.stat().st_nlink==1 and src.stat().st_uid==os.getuid() and not src.stat().st_mode&0o022
        assert sha(src)==one['sha256'] and re.fullmatch(r'jit_train_step-[a-f0-9]{64}-cache',src.name)
        if one['window']<320:assert sha(CACHE/src.name)==one['sha256']
    assert 16*2**30<one['temp_bytes']<19*2**30 and one['cache_file'].startswith('jit_train_step-e954220cf001')
    return src,dict(at=now(),code='S1',run_id=S1,pid=LIVE['S1'],backend='GPU',settings='3.10.0; x64; batch 32; original graph',
        build=build,reload=recheck,build_resources=a,reload_resources=b,wall_compile_delta_s=round(one['compile_or_load_s']-two['compile_or_load_s'],3),
        training_updates_by_builder=0,formal_read_event=False,formal_320_observed=False)
def live():
    v=read(FEEDBACK)['tracks'].get('S1')
    if v:assert v['run']==S1
    return v
def main():
    with (BASE/'s1-install.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd=pidfd(LIVE['S1'])
        src,item=proof()
        target=CACHE/src.name
        v=live()
        assert v and v['horizon']==256 and v['epoch']<4998 and time.time()-v['ts']<650
        assert not os.path.lexists(target) and not record.exists()
        ch=Changes();fb=ch.add(FEEDBACK.parent,MOVED);name=ch.add(CACHE,1|MOVED|CLOSE)
        with tempfile.NamedTemporaryFile(dir=CACHE,prefix='.s1-warm-') as f:
            with src.open('rb') as inp:shutil.copyfileobj(inp,f)
            f.flush();os.fsync(f.fileno())
            assert sha(Path(f.name))==item['build']['records'][-1]['sha256']
            guard()
            assert not select.select([fd],[],[],0)[0]
            os.link(f.name,target)
        item.update(inserted=now(),prior_epoch=v['epoch'],no_overwrite=True)
        write(record,item)
        print(now(),'published at epoch',v['epoch'],flush=True)
        while True:
            ready=select.select([fd,ch.fd],[],[])[0]
            if fd in ready:
                item['observation_ended']='original process exited';break
            changed=False
            for wd,mask,n in ch.take():
                if wd<0:raise RuntimeError('inotify overflow')
                if wd==name and n==target.name and mask&1 and not item['formal_read_event']:
                    item.update(formal_read_event=True,first_access=now(),read_scope='cache IN_ACCESS; process identity cross-checked by subsequent live train events')
                    changed=True
                if wd==fb and n==FEEDBACK.name:
                    v=live()
                    if not v:continue
                    if v['epoch']>=5000 and v['horizon']==320 and not item['formal_320_observed']:
                        guard()
                        item.update(formal_320_observed=True,observed=now(),epoch=v['epoch'])
                        changed=True
                    if v['epoch']>=5001 and item['formal_320_observed']:
                        item['observation_ended']='320-step continuation verified'
                        write(record,item);return
            if changed:write(record,item)
        write(record,item)
if __name__=='__main__':main()
