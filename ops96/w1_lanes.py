"""D54: add W2 and W4 to the existing admission lock. The incumbent six stay with their owners."""
from common import *
import os,time,fcntl,psutil,uuid,traceback
import w1_parent as review
from relay_policy import require
import fill_runtime as rt,fill_policy as fp,future_env as future
from mix_gate import outstanding
from admission_flow import g,note
from core_priority import CoreFirst
from fill_dispatch import pidfd
from measure import check_free

GATE=STATE/'successor-registration.lock'
AREA=rt.AREA
PUB=review.PUB
TOOL=future.EXTENSION
BASE='889d6cda102bd1a5a8952eaeb1767e9be5e3ce0f'
PIDS={'P1':159394,'S1':336007,'F1':68857,'F2':69057,'U1':166501,'U2':70067}

def pick(tasks,hw,used,skip=()):
    snapshot=fp.budget(tasks,hw,used,False)
    avail=snapshot['available_mib']-fp.RESERVE
    if (snapshot['slots']<=0 or hw['anon_mib']>=56000 or hw['disk_free_gib']<=50
        or any(m['status']=='preparing' for m in tasks.values())):return None
    for c in review.CHILDREN:
        if c in tasks or c in skip:continue
        q=fp.FRACTIONS[c];cost=fp.cost(c,q,hw['total_mib'])
        if avail>=cost:return dict(snapshot,action=c,fraction=q,cost_mib=cost)
    return None

def snapshot():
    rt.guard_master()
    tasks=rt.current()
    return tasks,check_free(),rt.identify(tasks)

def package(code):
    future.require_pending(code)
    require(not list((ROOT/'runs').glob(code+'-*')) and not (PUBLIC/'r2'/code/'manifest.json').exists(),'duplicate W run')
    require(rt.REVISION==BASE and not git(TOOL,'status','--porcelain'),'kit changed')
    return review.released(code,read(PUBLIC/'r0/jobs.json'))

def gpu_env(c):
    env=future.worker_env(c)
    env.update(CUDA_VISIBLE_DEVICES='0',JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='gpu',
        OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',
        PYTHONFAULTHANDLER='1')
    return env

def worker(key,fd):
    t=read(AREA/'tickets'/(key+'.json'))
    c=t['action']
    require(t['git']==BASE and t['parent_pid']==os.getppid() and t['key']==key and c in review.CHILDREN,'issuer')
    require(t['controller_commit']==g.HERE_GIT and t['certificate']==sha(review.CERT),'revision')
    require(not (AREA/'events'/(key+'.exit')).exists() and not (AREA/'events'/(key+'.allocated')).exists(),'spent')
    with os.fdopen(fd,'a') as lock:
        require(os.path.samestat(os.fstat(fd),GATE.stat()),'lock path')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parent=package(c)
        snap=pick(*snapshot(),skip=t['skip'])
        if not snap or snap['action']!=c or snap['fraction']!=t['fraction']:return 75
        # Common.py and inventory remain the immutable 889d execution base for
        # incumbent identity checks. Queue and qualification are explicitly versioned.
        from fill_worker import Driver,schedule
        require(Path(schedule.__code__.co_filename).resolve()==TOOL/'server96/queue96.py','wrong queue')
        driver=Driver(t);driver.lock=lock;driver.w1_review=True
        require(parent['training_exit_code']==143 and parent['checkpoint_sha256']==review.BEST,'parent')
        return driver.dispatch()

class WithPayload(CoreFirst):
    def __init__(self,lease,supervisor):
        super().__init__(lease,supervisor)
        self.w_children={}
        self.w_spent=set()
        self.w_open=None
        self.w_last=None
        self.w_recheck=None
        self.w_deferrals={}

    def harvest_payload(self):
        for key,(p,fd,t) in list(self.w_children.items()):
            if self.w_open==key and (AREA/'events'/(key+'.allocated')).exists():
                self.w_open=None
                note('payload_allocated',key=key)
            rc=p.poll()
            if rc is None:continue
            p.wait();os.close(fd);del self.w_children[key]
            if self.w_open==key:self.w_open=None
            c=t['action'];m=rt.manifest(c)
            write(AREA/'events'/(key+'.exit'),dict(key=key,worker_exit=rc,reported=m.get('status'),run_id=m.get('run_id')))
            note('payload_worker_exit',key=key,worker_exit=rc,reported=m.get('status'))
            if rc==75 and not m:
                signature=(c,tuple(sorted(t['committed_mib'])))
                self.w_deferrals[signature]=self.w_deferrals.get(signature,0)+1
                self.w_recheck=signature if self.w_deferrals[signature]>=2 else None
            else:self.w_spent.add(c)

    def dispatch_payload(self,t):
        c=t['action'];parent=package(c)
        require(self.lease.locked and not self.w_open and c not in self.w_spent,'admission lock')
        key=c+'-'+uuid.uuid4().hex[:12]
        t=dict(t,key=key,at=now(),parent_pid=os.getpid(),controller_commit=g.HERE_GIT,
            git=BASE,skip=sorted(self.w_spent),certificate=parent['parent_review_sha256'],parent_sha256=review.BEST)
        fd=self.lease.handle.fileno()
        cmd=['taskset','-c',fp.AFFINITY[c],sys.executable,'-B','-u',str(TOOL/'ops96/w1_entry.py'),'worker',key,str(fd)]
        self.w_open=key
        self.waiting=None;self.parked=None;self.baseline={};self.since=time.time()
        write(AREA/'tickets'/(key+'.json'),t)
        try:
            with (ROOT/'logs'/('fill-'+key+'.log')).open('xb') as log:
                proc=sp.Popen(cmd,env=gpu_env(c),pass_fds=(fd,),stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,
                              cwd=ROOT,start_new_session=True)
        except Exception:
            self.w_open=None
            write(AREA/'events'/(key+'.exit'),dict(key=key,worker_exit=None,reported='launch_error'))
            raise
        self.w_children[key]=(proc,pidfd(proc.pid),t)
        note('payload_qualification',key=key,ticket=t)

    def tick(self):
        self.harvest_payload()
        if self.w_open:
            self.emit('watch','qualifying_payload',{},ticket=self.w_children[self.w_open][2])
            return
        pending=outstanding(AREA)
        # Do not take a lock while a worker has already been released to qualify.
        if not self.lease.locked and not pending:self.lease.arm()
        if self.lease.locked and not any(t['key'] in self.handed for t in pending):
            try:
                tasks,hw,used=snapshot()
                resources=fp.budget(tasks,hw,used,False)
                sel=pick(tasks,hw,used,self.w_spent)
                summary=(tuple(sorted(used)),tuple(c for c in review.CHILDREN if c not in tasks and c not in self.w_spent),
                         sel and sel['action'],resources['slots'],hw['anon_mib']>=56000,hw['disk_free_gib']<=50)
                if summary!=self.w_last:
                    self.w_last=summary
                    write(PUB/'admission.json',dict(at=now(),git=g.HERE_GIT,pid=os.getpid(),owners=summary[0],
                        waiting=summary[1],eligible=summary[2],resources=resources,order=review.CHILDREN,
                        certificate=sha(review.CERT),spent=sorted(self.w_spent)))
                if sel and (sel['action'],tuple(sorted(sel['committed_mib'])))!=self.w_recheck:
                    try:self.dispatch_payload(sel)
                    except (ValueError,FileNotFoundError,AssertionError,OSError):
                        if self.w_open:raise
                        self.w_spent.add(sel['action'])
                        note('payload_rejected',candidate=sel['action'])
                        traceback.print_exc()
                    else:return
            except (ValueError,FileNotFoundError,ProcessLookupError,psutil.Error):
                if self.w_open:raise
                # Uncertain ownership or transient qualification: ordinary controller retains its checks.
                pass
        super().tick()

def start_check():
    assert g.HERE_GIT==git(TOOL,'rev-parse','HEAD') and sys.flags.optimize==0
    require(not git(TOOL,'status','--porcelain') and not git(KIT,'status','--porcelain'),'kits')
    supervisor=165546
    require(os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu','CPU gate')
    require(psutil.Process(supervisor).cmdline()==['python','-B','-u',str(ROOT/'kits/fill-2e96da14a0a1/ops96/u1_dispatch.py'),'wait'],'dispatcher')
    require(not outstanding(AREA) and not (STATE/'backfill310.finished').exists(),'not quiet')
    tasks,hw,used=snapshot()
    require(set(used)==set(PIDS) and not pick(tasks,hw,used),'six live lanes')
    for c,pid in PIDS.items():
        require(pid in rt.procs() and tasks[c]['status']=='training' and Path(psutil.Process(pid).cwd())==ROOT/tasks[c]['training_path'],'lane changed')
    for c in review.CHILDREN:package(c)
    return supervisor
