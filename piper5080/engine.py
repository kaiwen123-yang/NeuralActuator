"""PiPER H version of the no-load rollout. Imports the pinned upstream network directly."""
import time,json
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import optax
from mujoco import mjx
from models.transformer import TransformerActuator
from recordings import UP,HERE,require,config,ROOT,Split,dump,sha
from plant import make


def pack(y):return jnp.concatenate([y,-y[6:7]])

def features(feat,q,v):
    # Preserve the 6 recorded arm commands, 6 currents, 6 voltages,
    # 6 temperatures and commanded finger. Replace all simulated channels.
    mm=1000*q[6:7]
    return jnp.concatenate([feat[:6],q[:6],mm,feat[13:19],v[:6],feat[25:38],
                            feat[:6]-q[:6],feat[37:38]-mm])

def smooth(x):
    return jnp.where(jnp.abs(x)<1.,.5*x*x,jnp.abs(x)-.5)

def optimizer(cfg):
    lr=float(cfg['lr'])
    sched=optax.warmup_cosine_decay_schedule(init_value=.01*lr,peak_value=lr,
        warmup_steps=int(cfg['lr_warmup_epochs']),decay_steps=cfg.get('lr_decay_epochs',cfg['epochs']),end_value=.1*lr)
    tx=optax.chain(optax.clip_by_global_norm(cfg['grad_clip']),
        optax.adamw(sched,b2=cfg.get('adam_b2',.999),weight_decay=cfg['weight_decay']))
    if cfg['skip_nonfinite_updates']:tx=optax.apply_if_finite(tx,max_consecutive_errors=200)
    return tx

class Engine:
    def __init__(self,cfg):
        self.cfg=cfg
        require('transformer' in cfg['model_type'] and cfg['use_gated_attention'] and cfg['sim_step_size']==4
                and cfg['data_dt']==.017 and cfg['goal_aperture_noise_std']==0,'recipe')
        self.net=TransformerActuator(**{k:cfg[k] for k in ('hidden_dim','latent_dim','num_heads','num_layers',
             'dropout_rate','d_ff','pool_type','use_gated_attention')},n_joints=7,zero_init_head=cfg['zero_init_torque_head'])
        self.tx=optimizer(cfg)
        self.m=make()
        self.model=mjx.put_model(self.m)
        self.base=mjx.make_data(self.model)
        self.update=jax.jit(self.make_update())
        self.validate=jax.jit(self.compute_loss(False))
        self.predict=jax.jit(self.make_predict())
    def initial(self):
        key,init=jax.random.split(jax.random.PRNGKey(0))
        p=self.net.init({'params':init,'dropout':init},jnp.ones((1,360)),jnp.ones((1,45)),None,ts=.017)
        return (p,self.tx.init(p),p),key
    def torque(self,p,hist,frame,rng,train):
        rngs=None
        if train:
            a,b=jax.random.split(rng)
            rngs={'dropout':a,'gumbel':b}
        tau,_,_,_,_,_=self.net.apply(p,hist.reshape(1,-1),frame[None,:],None,ts=.017,training=train,rngs=rngs)
        lim=jnp.array([5.]*6+[self.cfg['gripper_torque_clip']],dtype=tau.dtype)
        return jnp.clip(tau[0],-lim,lim)
    def advance(self,q,v,warm,u):
        # Reset fields that MJX recomputes each step. Propagate all independent
        # dynamical state, including the solver's previous accelerations.
        d=self.base.replace(qpos=q,qvel=v,qacc_warmstart=warm,ctrl=u)
        d=jax.lax.fori_loop(0,4,lambda i,z:mjx.step(self.model,z),d)
        q=jnp.concatenate([d.qpos[:6],jnp.clip(d.qpos[6:7],0,.05),jnp.clip(d.qpos[7:8],-.05,0)])
        v=jnp.nan_to_num(jnp.clip(d.qvel,-10.,10.),nan=0.,neginf=-10.,posinf=10.)
        return q,v,d.qacc_warmstart
    def compute_loss(self,train):
        advance=jax.checkpoint(self.advance,prevent_cse=False)
        def loss(p,key,batch,stats):
            mu,sd=stats
            norm=lambda x:jnp.clip((x-mu)/sd,-10.,10.)
            f,target,q0,v0,hist,valid=batch
            keys=jax.vmap(lambda k:jax.random.split(k,f.shape[1]))(jax.random.split(key,f.shape[0]))
            def single(f,y,q,v,history,mask,keys):
                h=jnp.where(mask[:,None],norm(history),0.)
                q=pack(q).at[:6].add(self.cfg['init_pos_noise_std']*jax.random.normal(keys[0],(6,)))
                v=pack(v)
                def tick(carry,inp):
                    q,v,w,h=carry
                    feat,goal,k=inp
                    current=norm(features(feat,q,v))
                    u=self.torque(p,h,current,k,train)
                    q,v,w=advance(q,v,w,u)
                    # Count corrupt steps before the original numerical fallback.
                    bad=~jnp.all(jnp.isfinite(q))
                    safe=jnp.nan_to_num(q,nan=0.)
                    q=safe.at[:7].set(jnp.where(jnp.isnan(q[:7]),goal,safe[:7]))
                    err=(q[:7]-goal)*jnp.array([1.]*6+[1000.])
                    return (q,v,w,jnp.concatenate([h[1:],current[None,:]],axis=0)),(err,bad)
                _,out=jax.lax.scan(tick,(q,v,jnp.zeros_like(v),h),(f,y,keys))
                return out
            err,bad=jax.vmap(single)(f,target,q0,v0,hist,valid,keys)
            joint=smooth(err[:,:,:6]).mean()
            slide=smooth(err[:,:,6]).mean()
            mae=jnp.mean(jnp.abs(err),axis=(0,1))*jnp.array([180/jnp.pi]*6+[1.])
            return self.cfg['pos_loss_weight']*(joint+self.cfg['gripper_loss_weight']*slide),(mae,bad.sum())
        return loss
    def make_update(self):
        gradfn=jax.value_and_grad(self.compute_loss(True),has_aux=True)
        ema=self.cfg['ema_decay']
        def update(state,key,batch,stats):
            p,o,e=state
            (loss,(mae,bad)),g=gradfn(p,key,batch,stats)
            gnorm=optax.global_norm(g)
            delta,o=self.tx.update(g,o,p)
            p=optax.apply_updates(p,delta)
            e=jax.tree.map(lambda a,b:ema*a+(1.-ema)*b,e,p)
            return (p,o,e),(loss,mae,gnorm,bad,optax.global_norm(delta))
        return update
    def make_predict(self):
        # As in evaluate_actuator.py, no target positions are supplied to
        # the scan; initial positions, zero velocity, zero history only.
        def predict(p,records,q0,stats):
            mu,sd=stats
            def single(f,q):
                def tick(carry,x):
                    q,v,h=carry
                    frame=jnp.clip((features(x,q,v)-mu)/sd,-10.,10.)
                    u=self.torque(p,h,frame,None,False).astype(jnp.float32)
                    d=self.base.replace(qpos=q,qvel=v,ctrl=u)
                    def sub(i,z):
                        z=mjx.step(self.model,z)
                        return z.replace(qpos=z.qpos.astype(jnp.float32),qvel=z.qvel.astype(jnp.float32))
                    d=jax.lax.fori_loop(0,4,sub,d)
                    q=jnp.concatenate([d.qpos[:6],jnp.clip(d.qpos[6:7],0,.05),jnp.clip(d.qpos[7:8],-.05,0)])
                    v=jnp.nan_to_num(jnp.clip(d.qvel,-10.,10.),nan=0.,neginf=-10.,posinf=10.)
                    return (q,v,jnp.concatenate([h[1:],frame[None,:]],axis=0)),(q[:7],u)
                q=pack(q)
                _,out=jax.lax.scan(tick,(q,jnp.zeros_like(q),jnp.zeros((8,45),dtype=jnp.float32)),f)
                return out
            return jax.vmap(single)(records,q0)
        return predict

def memory():
    s=jax.devices()[0].memory_stats() or {}
    return {k:round(s.get(k,0)/2**20,1) for k in ['peak_bytes_in_use','pool_bytes','bytes_in_use','bytes_limit']}

def warm_check(e,train,valid):
    state,key=e.initial()
    stats=train.normalize()
    report=[]
    for h in (256,128,192):
        batch=train.sample(np.random.default_rng(0),h)
        key,k=jax.random.split(key)
        t=time.monotonic()
        for rep in range(2):
            t=time.monotonic()
            out,record=e.update(state,k,batch,stats)
            jax.block_until_ready(out)
            loss,mae,gnorm,bad,delta=jax.device_get(record)
            row=dict(view=train.names[0],h=h,rep=rep,seconds=round(time.monotonic()-t,4),gpu_mib=memory(),
                     loss=float(loss),mae=mae.tolist(),grad=float(gnorm),bad_steps=int(bad),update_norm=float(delta))
            print('PRECHECK',json.dumps(row),flush=True)
            require(np.isfinite([loss,*mae,gnorm,delta]).all() and gnorm>0 and delta>0 and not bad,'nonfinite precheck')
            report.append(row)
    vbatch=valid.sample(np.random.default_rng(1),256)
    val=e.validate(state[0],key,vbatch,stats)
    loss,aux=jax.device_get(val)
    require(np.isfinite(loss) and not aux[1],"validation")
    print("VAL",float(loss),memory(),flush=True)
    return report

if __name__=='__main__':
    require(jax.default_backend()=='gpu','GPU not visible')
    print(jax.devices(),memory(),flush=True)
    from range_check import verify
    verify()
    engine=Engine(config('fixed'))
    print('created',memory(),flush=True)
    reports={}
    for name in ('fixed','moving'):
        reports[name]=warm_check(engine,Split(name,'train'),Split(name,'validation'))
        dump(ROOT/'precheck.json',reports)
    print('both ready')
