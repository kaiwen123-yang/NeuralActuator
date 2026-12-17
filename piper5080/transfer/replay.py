"""Reload three recorded endpoints on the same local 5080. No optimizer and no parameter updates."""
import fcntl
from bridge import *
from fit import open_ours
from snapshot import table
from evaluate import SCALE

def run():
    lock=(ROOT/'gpu.lock').open('rb')
    fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    gpu=gpu_check()
    e=Engine(config('fixed'))
    info={'device':gpu,'raw_only':True,'groups':{}}
    rows=[]
    for mode in CONFIG:
        folder=RUN/mode
        tests=Split(mode,'test')
        val=Split(mode,'validation')
        stats=Split(mode,'train').normalize()
        require(set(val.names).isdisjoint(tests.names),'holdout mixing')
        sources={'A':(OLD/mode,'at_000500',read(R2/'pause.json')['groups'][mode]['hash_sha256']['at_000500.pkl']),
                 'B0':(folder,'at_000000',read(REPORT/'mapping.json')['groups'][mode]['converted_sha256']),
                 'B':(folder,'at_000500',read(REPORT/'checks_500.json')[mode]['weight_sha256'])}
        result={}
        for name,(directory,tag,digest) in sources.items():
            weight=directory/(tag+'.pkl')
            require(sha(weight)==digest,'weight identifier')
            ck=open_ours(weight)
            require(all(np.array_equal(x,y) for x,y in zip(stats,ck['normalization'])),'normalization')
            p=ck['params']
            # Reload and replay every valid element, not just aggregate means.
            x=raw_predictions(e,p,stats,tests)
            pred=archive(tests,x)
            max_q=0.;max_u=0.;same=True
            with np.load(directory/(tag+'.npz'),allow_pickle=False) as saved:
                require(set(pred)==set(saved.files),'missing keys')
                for key,seq in pred.items():
                    z=saved[key]
                    require(np.array_equal(np.isfinite(z),np.isfinite(seq)),'support changed')
                    if key.endswith('_start'):
                        require(np.array_equal(z,seq),'origins changed')
                        continue
                    same=bool(same and np.array_equal(z,seq,equal_nan=True))
                    if key.endswith('_q'):max_q=max(max_q,float(np.nanmax(np.abs(z-seq)*SCALE)))
                    if key.endswith('_u'):max_u=max(max_u,float(np.nanmax(np.abs(z-seq))))
            # Validation uses the same segment-wise cold-start protocol, not the stochastic training loss.
            v=score(val,raw_predictions(e,p,stats,val))
            t=score(tests,x)
            result[name]=dict(checkpoint_sha256=digest,test_all_values_equal=same,
                  max_abs_q_delta_deg_or_mm=max_q,max_abs_control_delta=max_u,
                  test_replay_arm_deg=t['mean_arm_deg'],test_replay_finger_mm=t['mae'][6],
                  validation=dict(files=v['files'],steps=v['steps'],arm_deg=v['mean_arm_deg'],
                                  finger_mm=v['mae'][6],mae=v['mae']))
            for rid,data in v['tasks'].items():
                rows.append(dict(group=mode,method=name,trial=rid,steps=data['n'],
                     arm_deg=np.mean(data['mae'][:6]),single_finger_mm=data['mae'][6],
                     **{f'J{k+1}_deg':x for k,x in enumerate(data['mae'][:6])}))
            print(mode,name,'identical',same,'max diff',max_q,max_u,'validation',v['mean_arm_deg'],v['mae'][6],flush=True)
        info['groups'][mode]=result
    dump(REPORT/'replay.json',info)
    table(REPORT/'validation.tsv',rows)
if __name__=='__main__':run()
