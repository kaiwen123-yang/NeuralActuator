"""Original-only queue with optional independently qualified workers. No wall-clock training limit. Never resumes a partial run."""
from common import *
from audit import audit
from measure import observe,wait_idle,check_free
from evaluate import evaluate
from history import snapshot
import traceback,pickle,time,shutil,yaml,numpy as np,tempfile,re
from preflight import attempt
def check_arrays(a):
    if isinstance(a,dict) or hasattr(a,'items'):
        return sum(check_arrays(v) for v in a.values())
    if isinstance(a,(list,tuple)):return sum(check_arrays(v) for v in a)
    x=np.asarray(a)
    assert x.size and np.isfinite(x).all()
    return x.size

def validate(run,out,m,item):
    src=run/'code/NeuralActuator'
    output=src/'outputs'
    job=item['job'];cfg=item['settings']
    logdirs=list((output/('logs_'+job)).glob('run_*'))
    assert len(logdirs)==1
    log=logdirs[0]
    info=snapshot(run,out,item)
    assert info and info['all_logged_train_finite']
    text=(log/'log.txt').read_text(errors='replace')
    cause='author_early_stop' if 'EARLY STOPPING:' in text else 'budget'
    assert cause=='author_early_stop' or info['epoch']+1==cfg['epochs']
    if item['parent']:
        assert 'Successfully loaded checkpoint' in text and 'Resume path not found' not in text
        assert sha(src/cfg['resume_from'])==m['parent_checkpoint_sha256']
    assert sha(src/'configs'/(job+'.yaml'))==item['config_sha256']
    source_ok(src)
    records=[]
    paths={name:output/f'{job}_params_{name}.pkl' for name in ('best_train','best_val','best_test','last')}
    paths.update(final=output/(job+'_params.pkl'),log_last=log/'last_params.pkl')
    if (log/'best_test_ema_params.pkl').exists():paths['best_test_ema']=log/'best_test_ema_params.pkl'
    if cfg.get('eval_ema_params'):assert 'best_test_ema' in paths
    for role,path in paths.items():
        if role=='last' and not path.exists() and info['epoch']<cfg.get('save_last_interval',100):
            records.append(dict(role=role,status='before_periodic_save_interval'))
            continue
        assert path.is_file(),str(path)
        digest=sha(path)
        with path.open('rb') as f:ck=pickle.load(f)
        assert 'params' in ck and 'ema_params' in ck
        count=check_arrays(ck['params'])
        assert count==check_arrays(ck['ema_params'])>0
        normalized=bool(cfg.get('normalize_features',False))
        normhash=None
        if normalized:
            a,b=(np.asarray(ck[k]) for k in ('feature_mean','feature_std'))
            assert a.size==b.size==cfg['feature_dim'] and np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(b>0)
            normhash=hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()
        if role in ('best_train','best_val','best_test'):assert digest==sha(log/(role+'_params.pkl'))
        records.append(dict(role=role,status='verified',file=path.name,sha256=digest,parameters=count,
                             raw=True,ema=True,normalized=normalized,normalization_sha256=normhash))
    assert sha(paths['final'])==sha(paths['log_last'])
    tab(out/'checkpoints.tsv',records)
    ck=paths['best_test']
    m.update(checkpoint_sha256=sha(ck),checkpoint_file=str(ck.relative_to(run)),selection_rule='best_test',
             epoch=info['epoch'],stop_reason=cause,training_verified=True,training_summary=info)
    return ck

def record(m):
    write(STATE/'jobs'/(m['code']+'.json'),m)
    write(PUBLIC/'r2'/m['code']/'manifest.json',m)
    with (STATE/'events.jsonl').open('a') as f:
        print(json.dumps(dict(at=now(),code=m['code'],status=m['status'],run_id=m['run_id']),ensure_ascii=False),file=f)
    print(now(),m['code'],m['status'])

def schedule(only=None, successor=None, *, s1_retry=None, backfill=None, future_worker=None, p1_retry=None):
    if p1_retry is not None:
        if only!='P1' or any(v is not None for v in (s1_retry,successor,backfill,future_worker)) or p1_retry.code!='P1':
            raise ValueError('Invalid P1 recovery scope')
        p1_retry.check()
        successor=p1_retry
    elif future_worker is not None:
        from future_env import RESERVED,require_pending,FREEZE,DIGEST
        if only not in RESERVED or any(v is not None for v in (s1_retry,successor,backfill)) or future_worker.code!=only:
            raise ValueError('Wrong reserved job')
        require_pending(only)
        future_worker.check()
        successor=future_worker
    elif backfill is not None:
        if only not in ('W4','O1','X1','X2') or successor is not None or s1_retry is not None or backfill.code!=only:
            raise ValueError('Invalid backfill scope')
        if (STATE/'jobs'/(only+'.json')).exists():raise FileExistsError(only)
        backfill.check()
        successor=backfill
    elif s1_retry is not None:
        if only!='S1' or successor is not None or 'S1' in PARENTS or s1_retry.code!='S1':
            raise ValueError('Invalid S1 recovery scope')
        s1_retry.check()
        successor=s1_retry
    elif successor is not None:
        if only not in ('P2','P3','W2','W3') or successor.code!=only or only not in PARENTS:
            raise ValueError('Unsupported dependent job')
        if (STATE/'jobs'/(only+'.json')).exists():raise FileExistsError(only)
        successor.check()
    elif only is not None:
        from cohort import verify_lane
        verify_lane(only)
        assert only not in PARENTS and not (STATE/'jobs'/(only+'.json')).exists()
    retry=p1_retry if p1_retry is not None else s1_retry
    gate=read(STATE/'gate.json')
    assert gate['jobs']==sha(PUBLIC/'r0/jobs.json') and gate['source']==sha(PUBLIC/'r0/files.tsv')
    items=read(PUBLIC/'r0/jobs.json')
    existing=[read(p) for p in (STATE/'jobs').glob('*.json')]
    assert only or all(m['status'] not in ('training','evaluating','preparing') for m in existing),'Check existing process and run before any continuation'
    assert set(items)==set(JOBS)|{'external-M'}
    diag={k:read(STATE/(JOBS[k][0]+'.diagnostic.json')) for k in ['W1','S1']}
    if only is None:write(PUBLIC/'dispatch.json',dict(at=now(),concurrent_gpu_training=1,
        diagnostic_peaks={k:v['peaks'] for k,v in diag.items()},
        rationale='Only single-process training shapes measured. Simultaneous XLA compilation and full test peaks unverified.',
        priority=list(JOBS),external=['R2-M']))
    for code,(job,title,table) in JOBS.items():
        if only and code!=only:continue
        if (STATE/'jobs'/(code+'.json')).is_file() and retry is None and future_worker is None:continue
        item=items[code]
        assert job==item['job']
        parent=item['parent']
        cfg=item['settings']
        prev=read(STATE/'jobs'/(parent+'.json')) if parent else None
        primary='ema' if code=='W3' else 'raw'
        out=PUBLIC/'r2'/code
        m=dict(platform='D54',code=code,chain='R2-'+code[0],title=title,table=table,job=job,
             run_id=None,created_at=now(),git=git(KIT,'rev-parse','HEAD'),upstream_commit=REV,config_sha256=item['config_sha256'],
             dataset_sha256=item['dataset_sha256'],parent=parent,parent_checkpoint_sha256=None,checkpoint_sha256=None,
             selection_rule='best_test',parameter_variant=primary,epoch=None,training_exit_code=None,evaluation_exit_code=None,
             metrics_file=None,training_verified=False,status='preparing',seed=item['seed'],max_epochs=cfg['epochs'],batch=cfg['batch_size'],
             argv=['bash','scripts/train_'+job+'.sh','0'],environment_sha256=sha(STATE/'freeze.txt'))
        independent=bool(future_worker is not None and getattr(future_worker,'w1_review',False))
        if independent:
            from w1_parent import released,CK
            if code not in ('W2','W4') or parent!='W1' or future_worker.ck!=CK:
                raise ValueError('out-of-scope W1 admission')
            prev=released(code,items)
            m.update(parent_review_sha256=prev['parent_review_sha256'],parent_training_exit_code=143,
                     parent_basis='independently_verified_after_author_early_stop',
                     queue_sha256=sha(Path(__file__)),queue_revision=future_worker.ticket['controller_commit'])
        elif future_worker is not None:
            assert not parent or (prev and prev.get('training_verified') and prev.get('training_exit_code')==0 and prev.get('checkpoint_sha256'))
        if prev and not independent and (not prev.get('training_verified') or prev.get('training_exit_code')!=0 or not prev.get('checkpoint_sha256')):
            m.update(status='blocked_parent',reason=parent)
            record(m);continue
        if code in diag and diag[code]['status']!='passed':
            m.update(status='blocked_diagnostic',reason=diag[code]['directory'])
            record(m);continue
        try:
            checks=STATE/('recheck-'+code if only else 'recheck')
            assert audit(checks)==items and sha(checks/'files.tsv')==gate['source']
            if successor is not None:
                successor.check()
                m.update(successor.metadata())
            elif only:
                verify_lane(code)
                m.update(execution='MPS',allocation_fraction=float(os.environ['XLA_CLIENT_MEM_FRACTION']),
                         cpu_affinity=sorted(os.sched_getaffinity(0)),cohort=os.environ['NA96_COHORT'])
            else:wait_idle()
            if future_worker is not None:
                require_pending(code)
                assert m['environment_sha256']==sha(FREEZE)==DIGEST and m['mujoco']==m['mjx']=='3.10.0'
            run=attempt(ROOT/'runs',code+'-'+job)
            m.update(run_id=run.name)
            if retry is not None:retry.archive_previous()
            if future_worker is not None:require_pending(code)
            record(m)
            src=run/'code/NeuralActuator'
            import fcntl
            with (STATE/'worktree-create.lock').open('a') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                sp.run(['git','-C',str(SRC.parent),'worktree','add','--detach',str(run/'code'),REV],check=True)
            source_ok(src)
            (src/'outputs').mkdir(exist_ok=True)
            if prev:
                path=src/cfg['resume_from']
                old=ROOT/'runs'/prev['run_id']/prev['checkpoint_file']
                assert path.name==old.name and old.name==prev['job']+'_params_best_test.pkl'
                assert sha(old)==prev['checkpoint_sha256']
                assert not path.exists()
                shutil.copyfile(old,path)
                assert sha(path)==prev['checkpoint_sha256']
                m.update(parent_checkpoint_sha256=sha(path),parent_run_id=prev['run_id'])
            else:assert not cfg.get('resume_from')
            assert sha(src/'configs'/(job+'.yaml'))==item['config_sha256']
            assert sha(src/m['argv'][1])==item['script_sha256']
            shutil.copyfile(src/'configs'/(job+'.yaml'),run/'original.yaml')
            env_file=FREEZE if future_worker is not None else (STATE/'freeze.txt' if retry is None else retry.freeze)
            shutil.copyfile(env_file,run/'dependencies.txt')
            if retry is not None or future_worker is not None:assert sha(run/'dependencies.txt')==m['environment_sha256']
            m.update(status='training',training_started=now(),training_path=f"runs/{run.name}/code/NeuralActuator",
                     output_path=f"runs/{run.name}/code/NeuralActuator/outputs")
            record(m)
            res=(successor.observe if successor is not None else observe)(m['argv'],src,run)
            m.update(training_exit_code=res['exit_code'],training_s=res['elapsed_s'],peaks=res['peaks'],training_finished=res['at'])
            if res['exit_code']!=0:raise RuntimeError('upstream training exit '+str(res['exit_code']))
            if successor is not None:successor.check_loaded(run,m)
            checkpoint=validate(run,out,m,item)
            m.update(status='evaluating')
            record(m)
            failures=[]
            m['evaluation']={}
            for variant in (primary,'raw' if primary=='ema' else 'ema'):
                raw=run/'evaluation'/variant
                dest=out/variant
                try:
                    addon={'observer':successor.observe} if successor is not None else {}
                    checks=evaluate(job,src,checkpoint,m['checkpoint_sha256'],variant,raw,dest,**addon)
                    m['evaluation'][variant]=dict(status='verified',exit_code=0,**checks)
                    if variant==primary:m['metrics_file']='reports/server96/r2/'+code+'/'+variant+'/tasks.tsv'
                    if variant==primary:
                        cmd=[sys.executable,str(HERE/'figures96.py'),str(raw),str(dest),job,'R2 '+variant]
                        if code in ('W3','S1'):cmd.append('video')
                        with (run/'plots.log').open('w') as log:sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
                except Exception:
                    (run/('error-eval-'+variant+'.txt')).write_text(traceback.format_exc())
                    rc=read(raw/'exit.json')['exit_code'] if (raw/'exit.json').exists() else None
                    m['evaluation'][variant]=dict(status='failed_verification',exit_code=rc)
                    failures.append(variant)
                record(m)
            m['evaluation_exit_code']=m['evaluation'][primary]['exit_code']
            m.update(status='evaluation_incomplete' if failures else 'complete',finished=now())
            if failures:m['failed_variants']=failures
            record(m)
        except Exception as e:
            # No job or receipt exists before this stage. Never turn an admission
            # or pre-run verification issue into a failed author training result.
            if successor is not None and not m.get('run_id'):raise
            if (retry is not None or future_worker is not None) and read(STATE/'jobs'/(code+'.json'))['run_id']!=m['run_id']:raise
            detail=traceback.format_exc()
            print(detail)
            dest=ROOT/'runs'/m['run_id'] if m['run_id'] else STATE
            (dest/(code+'-first-error.txt')).write_text(detail)
            m.update(status='failed',failure_type=type(e).__name__,failure_at=now(),resources_after=check_free())
            if (dest/'console.log').exists():
                txt=(dest/'console.log').read_text(errors='replace')
                m['resource_exhausted']='RESOURCE_EXHAUSTED' in txt
                m['nan_abort']='FATAL ERROR: Loss is NaN' in txt
            record(m)
    if only:
        final=read(STATE/'jobs'/(only+'.json'))
        return 0 if final['status']=='complete' else 2
    finished=[read(STATE/'jobs'/(k+'.json')) for k in JOBS]
    write(PUBLIC/'server_queue_exit.json',dict(at=now(),scope='D54 seven chains only',outside='R2-M',
        verified=sum(m['status']=='complete' for m in finished),statuses={m['code']:m['status'] for m in finished}))
    if not all(m['status']=='complete' for m in finished):sys.exit(2)
if __name__=='__main__':schedule()
