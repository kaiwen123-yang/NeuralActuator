"""One-shot CPU inotify delivery to the original standalone evaluator after verified training exit."""
from audit16_capture import *
from eval15_keys import safe,install,derive,AREA
from signals96 import Changes,CLOSE,MOVED
from future_env import FREEZE,DIGEST
import fcntl,tempfile,traceback
ROSTER={'W2':'W2-e28e5e46e573','W4':'W4-b9452a213882'}
def target(c):
    assert c in ROSTER
    return AREA/'probes'/ROSTER[c]/'cache'
def proof(c):
    assert not sys.flags.optimize and os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=target(c);safe(dest,True)
    b,v=(read(OUT/(c+'-'+p+'.json')) for p in ('build','verify'))
    assert b['stage']==v['stage'] and b['cache_before']==v['cache_before']
    root=WORK/v['stage'];assert root.resolve()==root and root.parent==WORK
    item=read(OUT/'capture.json')['weights'][c+'-best_test']
    for rec,phase in [(b,'build'),(v,'verify')]:
        g=rec['graph']
        assert rec['pid_stable'] and rec['exit_code']==0 and rec['min_free_mib']>12000 and rec['peak_mib']<6100
        assert rec['phase']==phase and rec['source_sha256']==sha(WORK/'audit16_warm.py') and rec['driver_sha256']==sha(WORK/'audit16_prepare.py')
        assert rec['keys_sha256']==sha(ROOT/'eval15/eval15_keys.py') and g==read(root/phase/'receipt.json')
        assert g['job']==c and g['run_id']==item['run_id'] and g['admission']==ROSTER[c] and g['source']==REV
        assert g['steps']==g['trajectories']==0 and not g['x64'] and g['solver']=='3.10.0'
        assert g['shape_checkpoint_sha256']==item['sha256'] and g['normalization']==item['norm']
        assert g['compiled_sha256']==sha(root/phase/'cache'/g['staged'])
    graph=v['graph'];key=graph['key']
    src=root/'verify/cache'/graph['staged'];safe(src)
    assert key['loaded'] and key['name']=='jit_eval_single_task' and key['source']==b['graph']['staged']
    assert key['sha256']==graph['compiled_sha256']==b['graph']['compiled_sha256']==sha(src)
    desc=root/'verify/inputs'/graph['staged'].removesuffix('-cache')
    assert sha(desc/'entry.json')==key['input_sha256']
    assert derive(desc,root/'build/cache')==key['source'] and derive(desc,src.parent)==src.name
    assert derive(desc,dest)==key['alternate'] and re.fullmatch('jit_eval_single_task-[0-9a-f]{64}-cache',key['alternate'])
    assert key['alternate'] not in b['cache_before']
    assert all(sha(dest/name)==digest for name,digest in b['cache_before'].items())
    return src,dest/key['alternate'],graph
def evaluated(m,g):
    return bool(m.get('status')=='evaluating' and m.get('run_id')==g['run_id'] and m.get('admission')==g['admission']
      and m.get('training_verified') is True and m.get('training_exit_code')==0 and m.get('selection_rule')=='best_test'
      and m.get('stop_reason') in ('budget','author_early_stop') and m.get('upstream_commit')==REV
      and m.get('mjx')==m.get('mujoco')=='3.10.0' and m.get('environment_sha256')==DIGEST)
def handoff(c):
    src,dst,g=proof(c)
    m=getread(c);assert evaluated(m,g) and sha(FREEZE)==DIGEST
    orig=next(t for t in read(OUT/'capture.json')['jobs'] if t['code']==c)
    assert m['parent_checkpoint_sha256']==orig['parent_sha256'] and m['config_sha256']==orig['config_sha256']
    run=ROOT/'runs'/m['run_id'];d=run/'code/NeuralActuator';job=orig['job']
    assert d==ROOT/m['training_path'] and d.resolve()==d
    base=d/'configs'/(job.split('_ft')[0]+'.yaml')
    assert sha(base)==g['config_sha256'] and sha(d/'configs'/(job+'.yaml'))==m['config_sha256']
    assert sha(d/'evaluate_actuator.py')==g['evaluator_sha256'] and sha(d/yaml.safe_load(base.read_text())['mjcf_path'])==g['dynamics_sha256']
    ck=d/'outputs'/(job+'_params_best_test.pkl')
    assert run/m['checkpoint_file']==ck and sha(ck)==m['checkpoint_sha256'] and ck.resolve()==ck
    obj=pickle.loads(ck.read_bytes())
    assert content({k:obj[k] for k in ('feature_mean','feature_std')})==g['normalization']
    assert sha(ck)==m['checkpoint_sha256'] and evaluated(getread(c),g)
    if os.path.lexists(dst):return dict(status='already_present')
    added=install(src,dst,g['compiled_sha256'])
    return dict(status='delivered' if added else 'already_present',checkpoint_sha256=m['checkpoint_sha256'],key=dst.name,sha256=sha(dst))
def verify():
    passed=[]
    for c in ROSTER:
        src,dst,g=proof(c);m=getread(c)
        assert m['status']=='training' and not os.path.lexists(dst) and not evaluated(m,g)
        positive=dict(m,status='evaluating',training_verified=True,training_exit_code=0,stop_reason='budget')
        assert evaluated(positive,g) and evaluated(dict(positive,stop_reason='author_early_stop'),g)
        for k,val in [('training_exit_code',143),('training_verified',False),('status','training'),('run_id','wrong'),('stop_reason',None),
                      ('admission','wrong'),('selection_rule','last'),('mjx','3.17.0')]:
            assert not evaluated(dict(positive,**{k:val}),g)
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            copy=Path(td)/dst.name
            assert install(src,copy,g['compiled_sha256']) and not install(src,copy,g['compiled_sha256'])
            assert copy.stat().st_ino!=src.stat().st_ino and sha(copy)==sha(src)
            copy.write_bytes(b'occupied')
            try:install(src,copy,g['compiled_sha256'])
            except AssertionError:pass
            else:raise AssertionError('must refuse occupied target')
            assert copy.read_bytes()==b'occupied'
        passed.append(dict(code=c,run_id=m['run_id'],target_key=dst.name,digest=sha(src),cache_additions=0,negative_tests=8))
    write(OUT/'handoff-tests.json',dict(at=now(),passed=passed,script_sha256=sha(__file__)))
    print(passed,flush=True)
def listen():
    with (WORK/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(OUT/'handoff-tests.json')['script_sha256']==sha(__file__)
        dest=OUT/'handoff.json';assert not dest.exists()
        channel=Changes();channel.add(STATE/'jobs',CLOSE|MOVED)
        pending={c:proof(c)[2] for c in ROSTER}
        result={}
        def report():
            write(dest,dict(at=now(),mode='waiting' if pending else 'finished',pid=os.getpid(),pending=sorted(pending),results=result,
                  source=REV,trigger='inotify',gpu_work=False,submissions=0,training_writes=0))
        report()
        while pending:
            for c,g in list(pending.items()):
                m=getread(c)
                if m.get('status')=='training' and m.get('run_id')==g['run_id']:continue
                try:
                    if evaluated(m,g):entry=handoff(c)
                    else:entry=dict(status='not_qualified',state=m.get('status'))
                except Exception as err:
                    entry=dict(status='skipped',error=type(err).__name__);traceback.print_exc()
                result[c]=dict(entry,at=now());del pending[c];report()
            while pending:
                ev=list(channel.take())
                if any(w<0 for w,_,_ in ev):raise RuntimeError('inotify overflow')
                if any(n==c+'.json' for _,_,n in ev for c in pending):break
if __name__=='__main__':
    assert sys.argv[1:] in (['verify'],['listen'])
    if sys.argv[1]=='verify':verify()
    else:listen()
