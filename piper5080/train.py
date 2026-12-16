"""One CUDA process, two independent original no-load schedules, no network access."""
import argparse,datetime,fcntl,hashlib,os,pickle,sys,time,traceback
from pathlib import Path
import numpy as np
from recordings import CONFIG,Split,ROOT,HERE,config,dump,sha,require,MANIFEST,REV
from engine import Engine,jax,jnp,memory
from evaluate import raw_predictions,score_all,archive
import json

def stamp():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def save_file(path,x):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        pickle.dump(jax.device_get(x),f,protocol=5)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def save_pred(path,x):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**x)
    tmp.replace(path)

def horizon(c,epoch):
    for stop,h in zip(c['curriculum_epochs'],c['curriculum_steps']):
        if epoch<stop:return h
    return c['rollout_steps']

def accepted(c,r):
    return bool(r['files'] and r['worst_arm_deg']<c['target_mae_threshold'] and r['worst_slide_mm']<c['target_gripper_threshold'])

def snapshot_hash():
    return {name:sha(HERE/name) for name in ('engine.py','plant.py','recordings.py','evaluate.py','train.py','range_check.py')}

def message(log,**row):
    row.update(stamp=stamp())
    log.write(json.dumps(row,allow_nan=False)+'\n')
    log.flush()

class Job:
    def __init__(self,engine,name,root,resume=False):
        self.e,self.name,self.path=engine,name,root/name
        self.path.mkdir(exist_ok=resume)
        self.cfg=config(name)
        self.train,self.val,self.test=[Split(name,s) for s in ('train','validation','test')]
        self.stats=self.train.normalize()
        self.state,self.key=self.e.initial()
        self.rng=np.random.default_rng(seed=0)
        self.meta=dict(name=name,dataset=MANIFEST,source=REV,seed=0,params=sum(x.size for x in jax.tree.leaves(self.state[0])),
                       code=snapshot_hash(),train=self.train.audit(),validation=self.val.audit(),test=self.test.audit())
        self.step=0
        self.stopped=False
        self.best={s:None for s in ('train','val','test')}
        self.since=time.monotonic()
        self.seconds=[]
        if resume:
            # Only locally written recovery material. No external pickles.
            with (self.path/'resume.pkl').open('rb') as f:r=pickle.load(f)
            require(r['meta']==self.meta,'resume model or data mismatch')
            self.state=jax.device_put(r['state'])
            self.key=jax.device_put(r['key'])
            self.rng.bit_generator.state=r['random']
            self.step,self.best,self.stopped=r['next'],r['best'],r['stopped']
            self.restore_log()
        else:
            dump(self.path/'identity.json',self.meta)
            self.backup()
        self.log=(self.path/'steps.jsonl').open('a',buffering=1)
        print(stamp(),name,'next epoch',self.step,'parameters',self.meta['params'],flush=True)
    def restore_log(self):
        path=self.path/'steps.jsonl'
        if not path.exists():return
        lines=path.read_text().splitlines()
        if len(lines)>self.step:
            # Preserve any uncheckpointed tail. Never restore optimizer state from a weight-only file.
            tail=self.path/f"unrestored_{time.time_ns()}.txt"
            tail.write_text('\n'.join(lines[self.step:])+'\n')
            path.write_text('\n'.join(lines[:self.step])+('\n' if self.step else ''))
        require(len(lines)>=self.step,'resume log is missing')
    def backup(self):
        save_file(self.path/'resume.pkl',dict(meta=self.meta,next=self.step,state=self.state,key=self.key,
                  random=self.rng.bit_generator.state,best=self.best,stopped=self.stopped))
    def checkpoint(self,kind,epoch):
        file=self.path/(kind+'.pkl')
        save_file(file,dict(params=self.state[0],ema_params=self.state[2],normalization=self.stats,
                            epoch=epoch,identity=self.meta))
        return sha(file)
    def advance(self):
        if self.stopped:return
        c=self.cfg; ep=self.step
        h=horizon(c,ep)
        start=time.monotonic()
        batch=self.train.sample(self.rng,h,c['batch_size'])
        self.key,key=jax.random.split(self.key)
        state,result=self.e.update(self.state,key,batch,self.stats)
        loss,mae,grad,bad,update=jax.device_get(result)
        elapsed=time.monotonic()-start
        if not np.isfinite([loss,*mae,grad,update]).all() or int(bad):
            # Do not count non-finite updates, propagated target fallbacks or hidden optimizer skips as successful work.
            print(stamp(),self.name,'nonfinite',ep,loss,grad,bad,update,flush=True)
            self.backup()
            raise FloatingPointError('nonfinite loss, gradient, model update or state')
        self.state=state
        self.seconds.append(elapsed)
        row=dict(epoch=ep,h=h,loss=float(loss),train_mae=mae.tolist(),grad_norm=float(grad),
                 update_norm=float(update),fallbacks=int(bad),seconds=round(elapsed,5))
        if self.best['train'] is None or loss<self.best['train'][0]:
            self.best['train']=[float(loss),ep]
            self.checkpoint('best_train',ep)
        if ep%c['val_interval']==0:
            batch=self.val.sample(self.rng,c['rollout_steps'],c['batch_size'])
            self.key,k=jax.random.split(self.key)
            vl,(vm,vb)=jax.device_get(self.e.validate(self.state[0],k,batch,self.stats))
            require(np.isfinite([vl,*vm]).all() and not vb,'invalid validation')
            row.update(val=float(vl),val_mae=vm.tolist())
            if self.best['val'] is None or vl<self.best['val'][0]:
                self.best['val']=[float(vl),ep]
                self.checkpoint('best_val',ep)
        if ep>0 and ep%c['eval_interval']==0:
            print(stamp(),self.name,'test start',ep,flush=True)
            pred=raw_predictions(self.e,self.state[0],self.stats,self.test)
            scores=score_all(self.test,pred)
            full=scores['segmented']
            require(full['files']==len(self.test.items),'missing evaluation tasks')
            metric=full['max_mean_arm_deg']
            row.update(test=metric,test_worst=full['worst_arm_deg'],grip_worst=full['worst_slide_mm'])
            self.stopped=accepted(c,full)
            if self.best['test'] is None or metric<self.best['test'][0]:
                self.best['test']=[metric,ep]
                self.checkpoint('best_test',ep)
                save_pred(self.path/'best_test.npz',archive(self.test,pred))
                dump(self.path/'best_test.json',dict(epoch=ep,scores=scores))
            dump(self.path/f'test_{ep:06d}.json',dict(epoch=ep,scores=scores,pass_all=self.stopped))
            if ep in (100,500,1000,2000,5000,10000,20000,30000) or self.stopped:
                self.checkpoint('at_%06d'%ep,ep)
                save_pred(self.path/f'at_{ep:06d}.npz',archive(self.test,pred))
            print(stamp(),self.name,'test',ep,full['mae'],'worst',full['worst_arm_deg'],full['worst_slide_mm'],flush=True)
        self.step=ep+1
        if self.step>=c['epochs']:self.stopped=True
        message(self.log,**row)
        if ep%10==0 or self.stopped or ep<3:
            info=dict(**row,name=self.name,next_epoch=self.step,best=self.best,stopped=self.stopped,stamp=stamp(),
                      median_update_s=round(float(np.median(self.seconds[-50:])),4),allocator_mib=memory())
            dump(self.path/'status.json',info)
            print(stamp(),self.name,ep,h,round(float(loss),6),round(float(grad),4),row.get('val'),info['median_update_s'],flush=True)
        if ep%100==0 or self.stopped:self.checkpoint('last',ep)
        if ep%25==0 or self.stopped or ep==1:self.backup()
        if self.stopped:
            dump(self.path/'finish.json',dict(epoch=ep,stamp=stamp(),reason='budget' if self.step>=c['epochs'] else 'all_task_thresholds',best=self.best))

def main():
    import signal,subprocess
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',required=True)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    require(a.run.isidentifier(),'run key')
    os.umask(0o077)
    lock=(ROOT/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require((ROOT/'precheck.json').exists(),'no preflight')
    pre=json.loads((ROOT/'precheck.json').read_text())
    require(all({r['h'] for r in pre[n] if r['grad']>0 and not r['bad_steps']}=={128,192,256} for n in CONFIG),'preflight incomplete')
    names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True)
    require('RTX 5080 Laptop' in names and jax.default_backend()=='gpu' and len(jax.devices())==1,'requires the personal GPU')
    from range_check import verify
    verify()
    shared=config('fixed')
    other=config('moving')
    for k in shared:
        if k not in ('log_dir','test_datasets','datasets','val_datasets','train_eval_datasets','model_out','validation_datasets'):
            require(shared[k]==other[k],'unshared setting '+k)
    e=Engine(shared)
    path=ROOT/a.run
    path.mkdir(exist_ok=a.resume)
    jobs=[Job(e,n,path,a.resume) for n in CONFIG]
    pause=[]
    def request(signum,frame):
        pause.append(signum)
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,request)
    print(stamp(),'start',names.strip(),memory(),flush=True)
    while any(not j.stopped for j in jobs):
        for j in jobs:
            if j.stopped:continue
            if pause or (path/'PAUSE').exists():
                for item in jobs:item.backup()
                print('paused at boundaries',pause,flush=True)
                sys.exit(75)
            j.advance()
    print('both completed',stamp(),flush=True)
if __name__=='__main__':main()
