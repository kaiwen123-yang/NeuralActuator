"""File-only PiPER H adaptation of Frank-ZY-Dou/Dynamics-Modeling 3926da3."""
from pathlib import Path
import hashlib,os,json,subprocess
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
UP=Path(os.environ["PHUP"])
ROOT=Path(os.environ["PHROOT"])
DS=Path(os.environ["PHDS"])
REV="3926da3d8631fbe7d7f42ac6f6d116608a001d03"
HASHES={
 "configs/no_load_no_gripper.yaml":"527ebb706bf106caac3c606a03aee87c2bf4b1195da5cdb9ff2642fb464e9a27",
 "configs/no_load_with_gripper.yaml":"c646cd5de6b4f51317f2a369c0376e1a57e199026bcc83c4d54f285b5fa9a6ad",
 "train_actuator_diffsim.py":"49580d2200c66e36b944d15162059d13630bd77725fa3c4eda3ea803c179adad",
 "models/transformer.py":"524a53b9d73ca27c7808ae052c472fbe9295bfdebb725c1e153e616216029490"}
MANIFEST="edb86d77395d647da21b40a79a97402184e7bf637e7b4af201dfdad496a636ca"
CONFIG=dict(fixed="configs/no_load_no_gripper.yaml",moving="configs/no_load_with_gripper.yaml")
# Layout: arm target, arm q, finger mm, arm mA, arm speed, volts, motor deg C,
# target finger mm, arm tracking error, finger error mm.
FLOOR=np.asarray([.05]*12+[1.]+[10.]*6+[.1]*12+[1.]*6+[1.]+[.05]*6+[1.],np.float32)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,why):
    if not ok:raise ValueError(why)
def dump(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)
def config(name):
    require(subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()==REV,'author SHA')
    subprocess.run(['git','-C',str(UP),'diff','--quiet','HEAD','--','models','configs','train_actuator_diffsim.py'],check=True)
    for k,h in HASHES.items(): require(sha(UP/k)==h,'changed '+k)
    require(sha(DS/'manifest.jsonl')==MANIFEST,'wrong dataset')
    d=yaml.safe_load((UP/CONFIG[name]).read_text())
    require(d['feature_dim']==36 and d['history_length']==8 and not d['use_residual_torque'],'wrong recipe')
    require(not any(d[k+'_loss_weight'] for k in ['gate','force','condition']),"no-load only")
    return d

def segments(ok,block,t):
    sep=np.flatnonzero((np.diff(ok.astype(np.int32))!=0)|(np.diff(block)!=0)|(np.diff(t)!=17_000_000))+1
    ix=np.r_[0,sep,len(ok)]
    return [(int(a),int(b)) for a,b in zip(ix,ix[1:]) if ok[a]]

def load_episode(meta):
    path=DS/meta["relative_root"]/'nad17.npz'
    require(sha(path)==meta['grid_sha256'],'altered input '+meta['id'])
    with np.load(path,allow_pickle=False) as archive:
        z={k:archive[k] for k in archive.files}
    q=z['q_rad']; width=z['grip_width_m']; t=z['t_ns']; ok=z['valid']
    a=z['arm_source_row']; g=z['grip_source_row']
    require((a[ok]>=0).all() and (g[ok]>=0).all() and not z['force_valid'].any(),'unavailable index or label')
    require((z['arm_submitted_ns'][a[ok]]<=t[ok]).all() and (z['grip_submitted_ns'][g[ok]]<=t[ok]).all()
            and np.all(z['source_ns']<=t[:,None]),'future input')
    goal=np.zeros_like(q); wgoal=np.zeros_like(width)
    goal[ok]=z['goal_table_rad'][a[ok]]
    wgoal[ok]=z['grip_goal_table_m'][g[ok],0]
    state=np.column_stack([q,width/2])
    feat=np.column_stack([goal,q,width*500,z['current_i16'],z['motor_rad_s'],z['voltage_V'],z['motor_C'],
                          wgoal*500,goal-q,(wgoal-width)*500]).astype(np.float64)
    require(feat.shape[1]==45 and np.isfinite(feat).all() and (width>=0).all() and (width<=.10).all(),'invalid input')
    segs=segments(ok,z['block'],t)
    require(sum(b-a for a,b in segs)==meta['rows17'],'view size')
    require(sum(max(0,b-a-9) for a,b in segs)==meta['history9_next_17'],'broken segment')
    return dict(id=meta['id'],family=meta['family'],split=meta['split'],t=t,feat=feat,state=state,segs=segs,ok=ok,
                wrist=z['wrist_index'],post=z['post_command'])

class Split:
    def __init__(self,mode,split):
        recs=[r for r in map(json.loads,(DS/'manifest.jsonl').read_text().splitlines())
              if r['split']==split and (r['family'] in ('jaw','pick_empty'))==(mode=='moving')]
        require(len(recs)==(10 if mode=='fixed' else 2)*(8 if split=='train' else 1),'group count')
        self.name=split
        self.items=[load_episode(m) for m in recs]
        self.names=[m['id'] for m in recs]
        self.slices=[]; self.paths=[]
        fs=[]; qs=[]; vs=[]; base=0
        for i,r in enumerate(self.items):
            chunks=[]
            for a,b in r['segs']:
                if b-a<2:continue
                f=r['feat'][a:b]
                y=r['state'][a:b]
                v=np.vstack([np.diff(y,axis=0)/.017,np.zeros((1,7))])
                fs.append(f); qs.append(y); vs.append(v)
                self.slices.append((i,a,b,base))
                chunks.append((base,base+b-a))
                base+=b-a
            self.paths.append(chunks)
        self.F=np.vstack(fs)
        self.Q=np.vstack(qs)
        self.V=np.vstack(vs)
        self.tables={h:self.support(h) for h in (128,192,256)}
    def normalize(self):
        require(self.name=='train','training statistics only')
        return self.F.mean(0).astype(np.float32),np.maximum(self.F.std(0).astype(np.float32),FLOOR)
    def support(self,h):
        # Preserve upstream uniform file sampling and exclusive upper boundary.
        groups=[]
        for name,chunks in zip(self.names,self.paths):
            ends=[]; n=0
            for lo,hi in chunks:
                if hi-lo-h-1>0:
                    n+=hi-lo-h-1
                    ends.append((n,lo))
            if n:groups.append((name,n,ends))
        return groups
    def draw(self,rng,h,size=16):
        pool=self.tables[h]
        which=rng.choice(len(pool),size=size,p=np.ones(len(pool))/len(pool))
        ids=[]; lo=[]
        for choice in which:
            _,n,ends=pool[choice]
            j=int(rng.integers(0,n)); prev=0
            for end,base in ends:
                if j<end:
                    ids.append(base+j-prev);lo.append(base);break
                prev=end
        return np.array(ids,np.int32),np.array(lo,np.int32)
    def sample(self,rng,h,size=16):
        idx,lo=self.draw(rng,h,size)
        w=idx[:,None]+np.arange(h)
        prev=idx[:,None]+np.arange(-8,0)
        return (self.F[w],self.Q[w+1],self.Q[idx],self.V[idx],
                self.F[np.maximum(prev,lo[:,None])],prev>=lo[:,None])
    def audit(self):
        return dict(files=self.names,segments=len(self.slices),used_rows=len(self.F),
                    supported={str(h):len(v) for h,v in self.tables.items()},
                    excluded={str(h):sorted(set(self.names)-{r[0] for r in v}) for h,v in self.tables.items()})

def inspect():
    info=dict(dataset=MANIFEST,upstream=REV,source_files=HASHES,features=45)
    for name in CONFIG:
        cfg=config(name)
        info[name]={}
        seen=set()
        for split in ('train','validation','test'):
            data=Split(name,split)
            require(not seen.intersection(data.names),'mixed splits')
            seen.update(data.names)
            info[name][split]=data.audit()
            if split=='train':
                mu,sd=data.normalize()
                require(np.isfinite(mu).all() and np.all(sd>=FLOOR),'norm')
                info[name]['config']={k:v for k,v in cfg.items() if not isinstance(v,(dict,list)) or k.startswith('curriculum')}
                info[name]['stats_sha256']=hashlib.sha256(mu.tobytes()+sd.tobytes()).hexdigest()
            print(name,split,data.audit()['supported'],data.audit()['excluded'])
    dump(HERE.parent/'reports/piper5080-r2/inputs.json',info)

if __name__=='__main__':inspect()
