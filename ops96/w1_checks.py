"""D54 execution-path checks with no training allocations and no changes to the six live owners."""
from common import *
import tempfile,shutil,statistics,time,signal
from unittest.mock import patch
from copy import deepcopy
import w1_lanes as lanes,exit_watch as ew,w1_parent as review
from w1_lanes import g,rt,fp,future,require
from relay_policy import check_shapes,ready
from fill_worker import parent,schedule
from preflight import link_inputs
from w1_activate import verify_previous
from slot_probe import inputs
from mix_policy import full

def old_tail():
    p=review.RUN/'samples.tsv'
    review.checked(p,'1f61627d804eaf878efb16af99b778de62b104789283fa8e96927efde9809363')
    origin=(review.FROZEN/'console.log').stat().st_mtime
    end=datetime.fromisoformat(read(review.PRIOR/'release.json')['at']).timestamp()
    rows=[]
    with p.open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            if origin+30<=float(row['unix_s'])<end:rows.append(row)
    def stats(name):
        values=[float(r[name]) for r in rows]
        return dict(min=min(values),median=statistics.median(values),max=max(values),mean=round(statistics.mean(values),4))
    return dict(samples_sha256=sha(p),post_done_grace_excluded_s=30,observations=len(rows),
        done=read(review.PRIOR/'sealed.json')['last_log_change'],signal=read(review.PRIOR/'release.json')['at'],
        elapsed_s=round(end-origin),process_vram_mib=stats('process_mib'),process_tree_cpu_pct=stats('cpu_pct'),
        process_tree_rss_mib=stats('rss_mib'),whole_board_gpu_pct=stats('gpu_pct'),
        native_stack_available=False,root_cause_confirmed=False,exit_code=143)

def run():
    sup=lanes.start_check()
    tasks,hw,used=lanes.snapshot()
    cases=[]
    def check(label,ok):
        require(ok,label)
        cases.append(label)
    def reject(label,cb):
        try:cb()
        except (AssertionError,ValueError,IndexError):check(label,True);return
        raise AssertionError(label)
    check('actual six full',not lanes.pick(tasks,hw,used))
    def vacant(keys,skip=(),**limits):
        q=deepcopy(tasks);u=dict(used);h=dict(hw,**limits)
        for k in keys:
            q[k].update(status='complete',training_exit_code=0)
            h['free_mib']+=u.pop(k)
        snap=lanes.pick(q,h,u,skip)
        return snap and snap['action']
    check('one small release insufficient',not vacant(['P1']))
    check('one medium release W4',vacant(['F1'])=='W4')
    check('large single release W2',vacant(['S1'])=='W2')
    check('two releases W2',vacant(['P1','F1'])=='W2')
    check('one spent W2',vacant(['F1','P1'],['W2'])=='W4')
    check('no retry after failure',not vacant(['S1'],['W2','W4']))
    check('disk guard',not vacant(['S1'],disk_free_gib=50))
    check('memory guard',not vacant(['S1'],anon_mib=56000))
    reject('foreign owner',lambda:lanes.pick(tasks,hw,dict(used,unregistered=1)))
    items=read(PUBLIC/'r0/jobs.json')
    check('W2 shape',check_shapes(items,'W2')['windows']==[128,256,320])
    check('W3 standard dependency',fp.PARENTS['W3']=='W2' and not ready(tasks['W1'],'W3',fp.PARENTS))
    reject('wrong child',lambda:review.released('W3',items))
    bad=deepcopy(items);bad['W4']['settings']['resume_from']='outputs/weight_all_params.pkl'
    reject('wrong weight',lambda:review.released('W4',bad))
    with patch.object(review,'CERT',review.PUB/'W2-input.json'):
        reject('wrong certificate',lambda:review.released('W2',items))
    check('real queue implementation',Path(schedule.__code__.co_filename).resolve()==lanes.TOOL/'server96/queue96.py')
    for c in review.CHILDREN:
        check(c+' exact parent',parent(c,items)==review.CK and not ready(tasks['W1'],c,fp.PARENTS))
        with tempfile.TemporaryDirectory(dir=review.PRIVATE) as scratch:
            d=Path(scratch);link_inputs(d)
            (d/'outputs').mkdir(exist_ok=True)
            shutil.copyfile(review.CK,d/review.REL)
            here=Path.cwd()
            try:
                os.chdir(d)
                # Only inspect the paths. No import of JAX in this section. CUDA stays hidden.
                with patch.dict(os.environ,JAX_PLATFORMS='cuda'):
                    meta=inputs(c,d)[-1]
                check(c+' diagnostic inputs',meta['parent_checkpoint_sha256']==review.BEST)
                (d/review.REL).write_bytes(b'damaged test copy')
                with patch.dict(os.environ,JAX_PLATFORMS='cuda'):
                    reject(c+' damaged copy',lambda:inputs(c,d))
            finally:os.chdir(here)
        env=lanes.gpu_env(c)
        check(c+' isolated backend',env['JAX_PLATFORMS']=='cuda' and env['CUDA_VISIBLE_DEVICES']=='0' and env['NA96_EXPECTED_MJX']=='3.10.0')
    # Exercise the worker entry in a fork, with a real inherited lock and private tickets.
    # Stop at the dispatch boundary. The child only reads metadata, never imports a GPU backend.
    import fcntl
    for c in review.CHILDREN:
        with tempfile.TemporaryDirectory(dir=review.PRIVATE) as tmp:
            temp=Path(tmp)
            gate=temp/'gate';key=c+'-011223344556'
            job=read(STATE/'jobs'/(c+'.json'))
            with gate.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fd=lock.fileno()
                ticket=dict(key=key,action=c,fraction=fp.FRACTIONS[c],parent_pid=os.getpid(),git=lanes.BASE,
                            certificate=sha(review.CERT),controller_commit=g.HERE_GIT,skip=[])
                write(temp/'tickets'/(key+'.json'),ticket)
                env=lanes.gpu_env(c)
                env.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu')
                child="""from w1_entry import *
import w1_lanes as wl,fill_worker as fw
from unittest.mock import patch
temp=Path.cwd()
wl.AREA=temp
wl.GATE=temp/'gate'
key,fd=sys.argv[1:]
t=read(temp/'tickets'/(key+'.json'))
c=t['action']
def check_driver(self):
    assert self.w1_review and self.code==c and self.lock.fileno()==int(fd)
    assert fw.parent(c,self.items)==wl.review.CK
    wl.future.validate_context(c,wl.gpu_env(c))
    assert self.private.is_relative_to(temp) and self.public.is_relative_to(temp)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'jax' not in sys.modules
    return 0
with patch.object(wl.rt,'AREA',temp),patch.object(wl.rt,'PUB',temp/'public'),patch.object(wl,'snapshot',return_value=()),patch.object(wl,'pick',return_value=t),patch.object(fw.Driver,'dispatch',check_driver):
    sys.exit(wl.worker(key,int(fd)))
"""
                sp.run([sys.executable,'-B','-c',child,key,str(fd)],pass_fds=(fd,),env=env,cwd=temp,check=True)
                with gate.open('a') as other:
                    try:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:pass
                    else:raise AssertionError('registration lock lost')
            check(c+' private ticket, inherited lock, driver, Python and solver routes',job==read(STATE/'jobs'/(c+'.json')))
    check('pidfd supported',hasattr(signal,'pidfd_send_signal'))
    for c in ('F1','F2','U2'):
        check(c+' MPS excluded',not ew.standalone(tasks[c]) and not ew.standalone(dict(tasks[c],execution='CUDA')))
    for c in ('S1','P1','U1'):
        check(c+' live standalone read only',ew.identity(tasks[c])[0][0]==lanes.PIDS[c])
        check(c+' not terminal',not ew.finished(ew.tail(ew.directory(tasks[c])/'console.log')))
    m=tasks['S1']
    check('grace boundary',ew.qualified(m,600,600,1,1,True))
    check('599s rejected',not ew.qualified(m,599,800,1,1,True))
    check('changed file rejected',not ew.qualified(m,601,599,1,1,True))
    check('pid changed rejected',not ew.qualified(m,600,600,1,2,True))
    check('exited rejected',not ew.qualified(m,600,600,1,1,False))
    check('evaluation rejected',not ew.qualified(dict(m,status='evaluating'),720,720,1,1,True))
    tail=ew.tail(review.FROZEN/'console.log')
    reject('missing Done',lambda:ew.conclusion(tail[:-6],13800,100000))
    reject('missing FPS',lambda:ew.conclusion(tail.replace('Inference FPS','Incomplete'),13800,100000))
    reject('wrong stop',lambda:ew.conclusion(tail,13700,100000))
    raw='Saving last model...'+tail.split('Saving last model...')[-1]
    reject('partial budget',lambda:ew.conclusion(raw,99998,100000))
    check('budget completed',ew.conclusion(raw,99999,100000)=='budget')
    with tempfile.TemporaryDirectory(dir=review.PRIVATE) as tmp:
        receipt=ew.verify_artifacts(tasks['W1'],Path(tmp),review.FROZEN/'console.log')
        check('real sealed W1 end check',receipt['epoch']==13800 and receipt['cause']=='author_early_stop' and receipt['final_sha256']==review.LAST)
    write(review.PUB/'post-Done.json',old_tail())
    check('live ownership unchanged',sup==lanes.start_check())
    previous=verify_previous()
    proof=dict(at=now(),git=g.HERE_GIT,supervisor=sup,cpu_only=True,checks=cases,live=list(used),
            baseline_ready=full(previous['tracks']),parent_reviewed=list(review.CHILDREN),sealed_validation=receipt,
            queue_sha256=sha(lanes.TOOL/'server96/queue96.py'),admission='synthetic releases using measured owners',
            gpu_training_launched=False,signals_sent=0)
    write(review.PUB/'checks.json',proof)
    print('checks passed',len(cases),g.HERE_GIT,flush=True)
