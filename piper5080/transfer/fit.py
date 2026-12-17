"""PiPER H route B. One CUDA device, two independent 500-update runs. No new scratch training."""
import argparse, fcntl, os, signal, time
import optax
from bridge import *
from train import stamp, message
from engine import memory
from range_check import report as check_margin

N=500
LOCKED=100
LR=(5e-5,1e-5)
ENDPOINTS={'Dense_0','Dense_3'}
AUX={f'Dense_{i}' for i in range(4,9)}

def subset(p,frozen):
    return {k:v for k,v in p['params'].items() if k not in AUX and (not frozen or k in ENDPOINTS)}

def rules(c,frozen):
    return optax.chain(optax.clip_by_global_norm(c['grad_clip']),
                       optax.adamw(LR[0 if frozen else 1],weight_decay=c['weight_decay']))

def apply_update(c,frozen):
    tx=rules(c,frozen)
    @jax.jit
    def step(p,ema,opt,g):
        gp=subset(g,frozen)
        base=subset(p,frozen)
        delta,opt=tx.update(gp,opt,base)
        values=optax.apply_updates(base,delta)
        mix=c['ema_decay']
        avg=jax.tree.map(lambda a,b:mix*a+(1-mix)*b,subset(ema,frozen),values)
        nxt={'params':{**p['params'],**values}}
        smooth={'params':{**ema['params'],**avg}}
        return (nxt,smooth,opt),(optax.global_norm(gp),optax.global_norm(delta),optax.global_norm(nxt))
    return step

def open_ours(p):
    # Locally generated optimizer and network only. The public sources use the restricted reader.
    with p.open('rb') as f:return pickle.load(f)

class Run:
    def __init__(self,mode,e,receipt,resuming):
        self.name=mode;self.path=RUN/mode
        self.c=config(mode); self.e=e
        self.groups={k:Split(mode,k) for k in ('train','validation','test')}
        self.stats=compatible(mode,self.groups)
        q=np.vstack([self.groups[k].Q[:,:6] for k in ('train','validation')])
        require(check_margin(q,e.m.jnt_range[:6])['passed'],'margin')
        info=receipt['groups'][mode]
        start=self.path/'at_000000.pkl'
        require(receipt.get('verified') and sha(start)==info['converted_sha256'] and
                info['source_sha256']==TRUSTED[mode] and receipt['model_code']==snapshot_hash(),'conversion receipt')
        obj=open_ours(start)
        require(obj['name']==mode and obj['dataset']==MANIFEST and obj['step']==0 and all(
            np.array_equal(a,b) for a,b in zip(self.stats,obj['normalization'])),'wrong initialization')
        self.meta=dict(group=mode,manifest=MANIFEST,source=TRUSTED[mode],initial=sha(start),code=versions(),
                       warm_updates=LOCKED,total=N,lr=LR,seed=0)
        self.rng=np.random.default_rng(0)
        self.key,_=jax.random.split(jax.random.PRNGKey(0))
        self.p=jax.device_put(obj['params']);self.ema=self.p
        self.opt=rules(self.c,True).init(subset(self.p,True))
        self.i=0;self.best=None; self.ticks=[]
        if resuming:
            s=open_ours(self.path/'resume.pkl')
            require(s['meta']==self.meta,'identity mismatch on resume')
            self.i=s['updates'];self.best=s['best_val']
            self.p,self.ema,self.opt,self.key=jax.device_put((s['params'],s['ema_params'],s['opt'],s['key']))
            self.rng.bit_generator.state=s['random']
            log=self.path/'steps.jsonl'
            old=log.read_text().splitlines()
            require(len(old)>=self.i,'resume log missing')
            if len(old)>self.i:
                (self.path/f'partial_{time.time_ns()}.txt').write_text('\n'.join(old[self.i:])+'\n')
                log.write_text(('\n'.join(old[:self.i])+'\n') if self.i else '')
        else:
            require(not (self.path/'steps.jsonl').exists(),'already trained')
            dump(self.path/'identity.json',self.meta)
            self.backup()
        self.log=(self.path/'steps.jsonl').open('a',buffering=1)

    def backup(self):
        save_file(self.path/'resume.pkl',dict(params=self.p,ema_params=self.ema,opt=self.opt,
                  key=self.key,random=self.rng.bit_generator.state,updates=self.i,meta=self.meta,best_val=self.best))

    def ck(self,tag):
        save_file(self.path/(tag+'.pkl'),dict(params=self.p,ema_params=self.ema,
                  normalization=self.stats,step=self.i,identity=self.meta))

    def step(self,grad,optimizers):
        if self.i>=N:return
        t0=time.monotonic();ep=self.i
        frozen=ep<LOCKED
        if ep==LOCKED:
            self.opt=rules(self.c,False).init(subset(self.p,False))
        f=self.groups['train'].sample(self.rng,128,16)
        self.key,k=jax.random.split(self.key)
        (loss,(mae,bad)),g=grad(self.p,k,f,self.stats)
        new,diagnostics=optimizers[frozen](self.p,self.ema,self.opt,g)
        loss,mae,bad,(gn,dn,pn)=jax.device_get((loss,mae,bad,diagnostics))
        require(np.isfinite([loss,*mae,gn,dn,pn]).all() and bad==0 and dn>0,'invalid update')
        self.p,self.ema,self.opt=new
        self.i+=1
        self.ticks.append(time.monotonic()-t0)
        record=dict(step=self.i,h=128,frozen=frozen,lr=LR[int(not frozen)],loss=float(loss),
                    mae=mae.tolist(),grad_norm=float(gn),delta_norm=float(dn),fallbacks=int(bad),
                    seconds=self.ticks[-1])
        # Keep the exact random draws used in A for these 500 updates, including validation draws.
        if ep%10==0:
            batch=self.groups['validation'].sample(self.rng,256,16)
            self.key,vk=jax.random.split(self.key)
            vl,(vm,vbad)=jax.device_get(self.e.validate(self.p,vk,batch,self.stats))
            require(np.isfinite([vl,*vm]).all() and not vbad,'invalid validation')
            record.update(val=float(vl),val_mae=vm.tolist())
            if self.best is None or float(vl)<self.best[0]:
                self.best=[float(vl),self.i];self.ck('best_val')
        if self.i%100==0:
            print(stamp(),self.name,'evaluate',self.i,flush=True)
            self.ck(f'at_{self.i:06d}')
            result=evaluate(self.e,self.name,self.i,self.p,self.stats,self.groups['test'],self.path)
            sm=result['scores']['segmented']
            record.update(arm_deg=sm['mean_arm_deg'],finger_mm=sm['mae'][6],passed=result['pass_all'])
        message(self.log,**record)
        if self.i%25==0 or self.i in (1,LOCKED+1):self.backup()
        if self.i%10==0 or self.i in (1,2,LOCKED+1):
            status=dict(name=self.name,stamp=stamp(),best_val=self.best,memory=memory(),
                        median_s=float(np.median(self.ticks[-30:])),**record)
            dump(self.path/'status.json',status)
            print(stamp(),self.name,self.i,'frozen',frozen,'loss',round(float(loss),5),'grad',round(float(gn),3),
                  'median',round(status['median_s'],3),'bad',int(bad),flush=True)
        if self.i==N:
            dump(self.path/'finish.json',dict(updates=self.i,reason='requested_500',stamp=stamp(),
                 weight=sha(self.path/'at_000500.pkl'),resume=sha(self.path/'resume.pkl'),best_val=self.best))
            self.log.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    lock=(ROOT/'gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    device=gpu_check()
    require((OLD/'PAUSE').exists() and not (RUN/'PAUSE').exists(),'preserve original pause')
    receipt=read(REPORT/'mapping.json')
    cfg=config('fixed')
    c2=config('moving')
    for key in ('hidden_dim','latent_dim','num_layers','num_heads','dropout_rate','d_ff','data_dt','batch_size',
                'grad_clip','weight_decay','ema_decay','init_pos_noise_std','gripper_loss_weight','pos_loss_weight'):
        require(cfg[key]==c2[key],'mismatched recipes')
    e=Engine(cfg)
    jobs=[Run(n,e,receipt,args.resume) for n in CONFIG]
    grad=jax.jit(jax.value_and_grad(e.compute_loss(True),has_aux=True))
    optimizers={b:apply_update(cfg,b) for b in (True,False)}
    pause=[]
    for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,lambda x,y:pause.append(x))
    print(stamp(),device,'BEGIN',[(j.name,j.i) for j in jobs],flush=True)
    while any(j.i<N for j in jobs):
        for j in jobs:
            if pause or (RUN/'PAUSE').exists():
                for item in jobs:item.backup()
                print(stamp(),'paused',flush=True);sys.exit(75)
            j.step(grad,optimizers)
    print(stamp(),'COMPLETE',[(j.name,j.i) for j in jobs],flush=True)

if __name__=='__main__':main()
