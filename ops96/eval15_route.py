"""CPU installation of preverified validation/rollout programs. No train_step, trainer signals or timers."""
import os,sys
assert not sys.flags.optimize and os.environ['JAX_PLATFORMS']=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
from common import *
from eval15_keys import BASE,OUT,AREA,safe,install,derive
from signals96 import Changes,CLOSE,MOVED
import cpu_cache as bridge
from o15_lane import setup as verify_o1,capacity,REG,TICKET,ALLOC,EXIT
from future_env import require_pending,DIGEST,FREEZE
import tempfile,numpy as np,fcntl,pickle,yaml,psutil,time,traceback,re
O1=AREA/'probes/O1-20261215a15d/cache'
W2=AREA/'probes/W2-e28e5e46e573/cache'
RECEIPT=PUBLIC/'parallel/cpu-20261212/cache.json'
EVIDENCE=OUT/'validated.json'
def checked_scope(code):
    assert code in ('W2','O1') and sha(FREEZE)==DIGEST
    source_ok()
    summary=read(OUT/(code+'-loaded.json'));run=summary['reload'];work=BASE/summary['stage']
    assert summary['code']==code and run['code']==code and work.parent==BASE and work.resolve()==work
    assert summary['exit_code']==0 and summary['min_free_mib']>=12000 and not summary['peers_changed']
    assert 0<summary['peak_mib']<=12771
    assert read(work/'verified.json')==run and run['cache_only'] and run['source']==REV
    assert run['training_steps']==run['scored_tasks']==0 and run['solver']=='3.10.0'
    for key,f in [('driver_sha256','driver'),('warm_sha256','warm'),('checker_sha256','keys')]:
        assert summary[key]==sha(BASE/('eval15_'+f+'.py'))
    items=read(PUBLIC/'r0/jobs.json');spec=items[code]
    assert sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs']
    assert sha(SRC/('configs/'+spec['job']+'.yaml'))==run['original_config']==spec['config_sha256']
    assert sha(SRC/spec['settings']['mjcf_path'])==spec['dynamics_sha256']
    suffix='_so101' if code=='O1' else ''
    assert run['trainer_sha256']==spec['source_sha256']==sha(SRC/('train_actuator_diffsim'+suffix+'.py'))
    assert run['evaluator_sha256']==sha(SRC/('evaluate_actuator'+suffix+'.py'))
    if code=='W2':
        assert bridge.match(items,'W3')=='W2'
        w3=items['W3']
        assert sha(SRC/'configs/weight_all_ft2.yaml')==w3['config_sha256']
        a,b=[yaml.safe_load((SRC/('configs/'+i['job']+'.yaml')).read_text()) for i in (spec,w3)]
        assert {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}=={
          'epochs','lr_warmup_epochs','force_huber_beta','lr_decay_epochs','lr','mask_invalid_force','curriculum_steps','eval_interval','resume_from','log_dir'}
        assert run['dataset_sha256']==w3['dataset_sha256']==spec['dataset_sha256']
        assert all(r['name']=='jit_eval_single_task' for r in run['records'])
        assert read(STATE/'jobs/W2.json')['run_id']=='W2-weight_all_ft1-iulkxoo9'
        source=W2;expected=work/'isolated'
    else:
        source=AREA/'probes/O1-guard-20261215/cache';expected=O1
        assert run['parent_sha256'] is None and run['seed']==1
    safe(source,True)
    assert [r['phase'] for r in run['records']]==(['validation'] if code=='O1' else [])+['train_eval_datasets','test_datasets']
    return summary,work,source,expected
def entries(code,dest):
    s,work,source,expected=checked_scope(code)
    ready=[]
    for row in s['reload']['records']:
        stage=work/'cache';desc=work/'inputs'/row['staging'].removesuffix('-cache')
        assert row['loaded'] and row['original_compile_s']>row['reload_s'] and sha(desc/'entry.json')==row['input_sha256']
        assert derive(desc,stage)==row['staging'] and derive(desc,source)==row['source'] and derive(desc,expected)==row['alternate']
        f=stage/row['staging'];prior=source/row['source']
        safe(f);safe(prior)
        assert sha(f)==sha(prior)==row['sha256']
        dst=dest/derive(desc,dest)
        assert dst.parent==dest and dst.name.startswith(row['name']+'-')
        assert f.stat().st_ino!=prior.stat().st_ino
        ready.append((f,dst,row))
    assert len({f.name for _,f,_ in ready})==len(ready)
    return ready
def check_normalization(m,ck):
    assert m['admission']=='W2-e28e5e46e573' and ck.resolve()==ck and ck.is_file()
    raw=pickle.loads(ck.read_bytes())
    fingerprint=hashlib.sha256(b''.join(np.asarray(raw[k]).tobytes() for k in ['feature_mean','feature_std'])).hexdigest()
    assert fingerprint==read(OUT/'W2-loaded.json')['reload']['norm_sha256']
    return fingerprint
def precheck():
    source_ok();require_pending('O1');require_pending('W3')
    assert not any(f.exists() for f in [TICKET,ALLOC,EXIT])
    assert capacity()[1]=='four_active' and verify_o1('verify')['mode']=='dual'
    assert psutil.Process(read(PUBLIC/'parallel/o1-20261215/admission.json')['pid']).cmdline()[-1]=='arm'
    safe(O1,True)
def deliver(code,dest):
    safe(dest,True);pairs=entries(code,dest)
    for f,target,r in pairs:
        if os.path.lexists(target):
            safe(target);assert sha(target)==r['sha256']
    out=[]
    for src,target,row in pairs:
        added=install(src,target,row['sha256'])
        out.append(dict(phase=row['phase'],sha256=sha(target),cache_id=target.name,
             size=target.stat().st_size,added=added))
    return out
def validate():
    precheck();passed=[]
    for code in ['W2','O1']:
        with tempfile.TemporaryDirectory(dir=BASE) as d:
            dest=Path(d);first=deliver(code,dest)
            assert all(r['added'] for r in first)
            assert not any(r['added'] for r in deliver(code,dest))
            one=dest/first[0]['cache_id']
            original=one.read_bytes();one.write_bytes(original+b'bad')
            try:deliver(code,dest)
            except AssertionError:assert one.read_bytes()==original+b'bad'
            else:raise AssertionError('collision not detected')
            passed.append(dict(code=code,independent_key_count=len(first),idempotent=True,wrong_content_rejected=True))
    m=read(STATE/'jobs/W2.json')
    ck=ROOT/m['output_path']/'weight_all_ft1_params_best_test.pkl'
    assert m['status']=='training'
    norm=check_normalization(m,ck)
    assert not (AREA/'probes/W3').exists()
    result=dict(at=now(),tests=passed,observed_normalization=norm,graph_checks=['W2','O1'],
                formal_launch=False,w3_parent_accepted=False,script_sha256=sha(__file__),
                verified_sources={k:sha(OUT/(k+'-loaded.json')) for k in ['W2','O1']})
    return result
def publish():
    assert not EVIDENCE.exists()
    report=validate()
    before={p.name:sha(p) for p in O1.glob('jit_*-cache')}
    assert len(before)==3 and all(n.startswith('jit_train_step-') for n in before)
    precheck()
    rows=deliver('O1',O1)
    precheck()
    assert all(sha(O1/name)==h for name,h in before.items())
    assert all(r['added'] for r in rows) and len(rows)==3 and not list(O1.parent.rglob('*.pkl'))
    write(EVIDENCE,dict(report,at=now(),preserved_training_entries=before,delivered_O1=rows,verified_total=6))
    print(rows,flush=True)
def handoff():
    # Listen to the existing CPU export receipt. No polling, issuing jobs or altering the existing listener.
    with (BASE/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=read(EVIDENCE)
        assert proof['script_sha256']==sha(__file__) and proof['verified_sources']['W2']==sha(OUT/'W2-loaded.json')
        assert len(entries('W2',BASE/'validation-only'))==2
        ch=Changes();ch.add(RECEIPT.parent,MOVED|CLOSE);ch.add(STATE/'jobs',MOVED|CLOSE);ch.add(STATE,MOVED|CLOSE)
        doc=OUT/'W3-routing.json'
        assert not doc.exists()
        def record(status,**kw):
            write(doc,dict(at=now(),mode=status,pid=os.getpid(),trigger='inotify',gpu_work=False,
                scope='W3 evaluation programs only',training_jobs_started=0,**kw))
            print(now(),status,kw,flush=True)
        record('waiting_for_verified_W2_and_W3_probe')
        while True:
            report=read(RECEIPT);w=read(STATE/'jobs/W2.json');child=read(STATE/'jobs/W3.json')
            if child['status']!='pending' or w['status'] in ('failed','evaluation_incomplete') or (STATE/'backfill310.finished').exists():
                record('closed_without_copy',parent=w['status'],child=child['status']);return
            candidates=[(k,r) for k,r in report['prepared'].items() if k.startswith('W3-') and r['child']=='W3']
            if candidates:
                key,item=candidates[-1]
                try:
                    assert item['state'] in ('prepared','no_new_keys') and item['parent']=='W2'
                    assert w['status']=='complete' and w['training_verified'] and w['training_exit_code']==w['evaluation_exit_code']==0
                    assert w['checkpoint_sha256']==item['parent_sha256']
                    assert all(w['evaluation'][t]['exit_code']==0 for t in ('raw','ema'))
                    src,dst,cksum=bridge.verify(key,'W3')
                    assert src==W2 and dst==AREA/'probes'/key/'cache' and cksum==w['checkpoint_sha256']
                    ck=ROOT/'runs'/w['run_id']/w['checkpoint_file']
                    assert sha(ck)==cksum
                    fingerprint=check_normalization(w,ck)
                    require_pending('W3')
                    assert bridge.verify(key,'W3')==(src,dst,cksum)
                    results=deliver('W2',dst)
                    assert len(results)==2 and all(r['cache_id'].startswith('jit_eval_single_task-') for r in results)
                    record('supplied',key=key,parent_sha256=cksum,normalization=fingerprint,files=results)
                except Exception as e:
                    record('skipped',key=key,error=type(e).__name__)
                    traceback.print_exc()
                return
            if report['mode']=='ended':record('source_closed');return
            while True:
                events=list(ch.take())
                if any(k<0 for k,_,_ in events):raise RuntimeError('lost events')
                if any(n in ('cache.json','W2.json','W3.json','backfill310.finished') for _,_,n in events):break
if __name__=='__main__':
    assert sys.argv[1:] in (['validate'],['publish'],['handoff'])
    if sys.argv[1]=='validate':print(validate())
    elif sys.argv[1]=='publish':publish()
    else:handoff()
