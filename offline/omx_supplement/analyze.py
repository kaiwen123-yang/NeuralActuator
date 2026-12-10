"""Cross-check paired telemetry, aggregate task means and frame counts, identify gate bouts."""
import os, json, hashlib, csv, re, itertools, shutil, statistics as st
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np, pandas as pd
from force_only_21 import plan,read_inputs,score,sha,SPEC,REV
import check_prefix as cp
S,D,A,X,U=[Path(os.environ[k]) for k in ('S','D','A','X','U')]
T=A/'tables';E=A/'evidence';RAW=A/'raw'
MODES=('rollout','force_only')
def save(dest,obj):dest.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def table(name,data):pd.DataFrame(data).to_csv(T/(name+'.tsv'),sep='\t',na_rep='NA',index=False)
def ratio(n,d):return float(n)/d if d else None
def mean(x):return float(np.mean(x)) if len(x) else None
def group(r):
    t=r['task']
    if r['group']=='force_sensor':return 'reference' if t.endswith('_ref') else 'contact'
    return 'empty' if 'no_force' in t else ('pick' if t.startswith('pick_') else 'hold')
def pair(r):
    y=pd.read_csv(S/r['source']);t,raw,vel=read_inputs(S,r['source'])
    ref=np.where(raw==-999,0.,raw);n=len(t);tag=ref[:,2]!=0
    pos=np.linalg.norm(ref,axis=1)>.01
    edges=np.where(tag[1:]!=tag[:-1])[0]+1 if r['group']=='weight_all' else np.array([],int)
    far=np.ones(n,dtype=bool)
    for i in edges:far&=np.abs(t-t[i])>.5
    slow=(np.max(np.abs(vel),axis=1)<.05)&tag
    quiet=np.convolve(slow.astype(int),np.ones(11,int),mode='same')==11
    masks={'full':np.ones(n,bool)}
    if r['group']=='weight_all':
        masks.update(tagged=tag,quiet=quiet,other_tagged=tag&~quiet,quiet_far=quiet&far,quiet_near=quiet&~far,
            near=~far,far=far,tagged_far=tag&far,tagged_near=tag&~far,unmarked=~tag,
            unmarked_far=~tag&far,unmarked_near=~tag&~far)
        if len(edges):
            assert len(edges)==2
            pre=np.arange(n)<edges[0];post=np.arange(n)>=edges[1]
            masks.update(pre=pre,post=post,pre_far=pre&far,post_far=post&far)
    d={}
    for k,path in [('rollout',S/'outputs'/(r['group']+'_rollouts')/(r['task']+'_rollout.npz')),('force_only',D/(r['task']+'.npz'))]:
        with np.load(path,allow_pickle=False) as z:
            assert all(np.isfinite(z[l]).all() for l in z.files)
            d[k]={i:z[i].astype(float) for i in z.files}
    return y.iloc[:-1].copy(),t,ref,pos,masks,edges,d
def stats(mask,z,ref,pos):
    e=abs(ref[mask]-z['force_pred'][mask]);p=z['gate'][mask];label=pos[mask];g=p>.5
    a=int((g&~label).sum());b=int((~label).sum());c=int((g&label).sum());nn=int(label.sum())
    return dict(frames=len(p),xyz_N=float(e.mean()),Fx_N=mean(e[:,0]),Fy_N=mean(e[:,1]),Fz_N=mean(e[:,2]),
        signed_z_bias_N=mean(z['force_pred'][mask,2]-ref[mask,2]),abs_z_sum_N=float(e[:,2].sum()),
        p_mean=mean(p),p_median=float(np.median(p)),p_on=mean(p[label]),p_off=mean(p[~label]),
        gate_on=int(g.sum()),gate_rate=mean(g),tp=c,positive=nn,fn=nn-c,nonpositive=b,opened_nonpositive=a,
        open_nonpositive_rate=ratio(a,b),recall=ratio(c,nn),precision=ratio(c,c+a),prob_brier=mean((p-label.astype(float))**2))
def segments(mask):
    for value,x in itertools.groupby(range(len(mask)),key=lambda i:bool(mask[i])):
        if value:
            ids=list(x);yield ids[0],ids[-1]
def prefix():
    src=U/'diagnostics.json'; local=X/'prefix-local.json';a=json.loads(src.read_text());b=json.loads(local.read_text())
    full=[];summary=[];matches=[];diffs=[];features=[]
    def visit(v,w,key):
        if type(v)!=type(w):raise AssertionError(key)
        if isinstance(v,dict):
            assert v.keys()==w.keys()
            for k in v:visit(v[k],w[k],key+'.'+k)
        elif isinstance(v,list):
            assert len(v)==len(w)
            for i in range(len(v)):visit(v[i],w[i],f'{key}[{i}]')
        else:assert v==w,key;matches.append(key)
    visit(a,b,'root');assert sha(src)==sha(local)
    for family in ('force_sensor','weight'):
        data=list(cp.records(S,family))
        for item in data:
            v=np.asarray(item['fields']['temp']).reshape(9,5)
            features.append(dict(family=family,label=item['label'],split=item['split'],direction=item['direction'],file=item['path'],
                         **{f'T{j+1}':x for j,x in enumerate(v.mean(0))}))
        for f,parts in b[family]['experiments'].items():
            for part,v in parts.items():
                summary.append(dict(family=family,feature=f,split=part,n=v['n'],correct=v['correct'],ambiguous=v['ambiguous'],
                  incorrect_decided=v['n']-v['correct']-v['ambiguous'],identical_to_supplied=True))
                for case in v['cases']:
                    full.append({**case, 'family':family, 'feature':f, 'split':part, 'nearest_classes':'|'.join(case['nearest_classes'])})
    temp=pd.DataFrame(features)
    force=temp[temp.family=='force_sensor']
    for dr,h in force.groupby('direction'):
        for split in ['train','validation','test','all']:
            k=h if split=='all' else h[h.split==split]
            z=k.groupby('label')[[f'T{i}' for i in range(1,6)]].mean()
            delta=z.loc['contact_file']-z.loc['reference_file']
            # Append an independent per-direction summary to a new list, not to raw input files.
            diffs.append(dict(direction=dr,split=split,n_files=len(k),**{f'dT{j}_C':delta[f'T{j}'] for j in range(1,6)}))
    assert len(features)==170 and len(full)==228
    table('prefix_cases',full);table('prefix_summary',summary);table('prefix_temperatures',features);table('prefix_deltas',diffs)
    save(E/'prefix_check.json',dict(public_files=len(features),frames_read=9*len(features),comparisons=len(full),
         leaf_values_checked=len(matches),differing_values=0,byte_identical=True,local_sha256=sha(local),supplied_sha256=sha(src),
         toolkit_sha256=sha(Path(os.environ['Z'])),input_files={f.name:sha(f) for f in U.iterdir() if f.is_file()}))
def main():
    prefix()
    pkg=json.loads((D/'paired.json').read_text());assert pkg['rev']==REV
    rows=pkg['results'];jobs=plan(S);assert len(rows)==len(jobs)==21
    details=[];events=[];bouts=[];art=[];wide=[];case_400=[];q5=[]
    for row,(group0,task,source,n,name) in zip(rows,jobs):
        assert (group0,task,source,n,name)==tuple(row[k] for k in ('group','task','source','n','checkpoint'))
        assert row==json.loads((D/(task+'.json')).read_text())
        assert sha(S/source)==row['csv_sha256'] and sha(S/'checkpoints'/name)==row['checkpoint_sha256']==SPEC[group0][3]
        y,t,ref,pos,m,edges,d=pair(row);assert len(t)==n
        assert np.max(abs(d['rollout']['gt_q']-d['force_only']['gt_q']))<1e-5
        log=(D/(task+'.log')).read_text()
        hit=re.search(r'latency after warmup: ([0-9.]+) ms \(gpu, (\d+) steps timed\)',log)
        assert hit and 'Force-only forward pass' in log and 'Traceback' not in log
        base=dict(task=task,subset=group(row))
        info=dict(**base,n=n,latency_ms=float(hit[1]),timed_steps=int(hit[2]),checkpoint=name,csv_sha256=row['csv_sha256'],
                  inference_log_sha256=sha(D/(task+'.log')),missing_z=row['force_only']['missing_z'])
        line=dict(**base,n=n)
        on=ref[:,2]!=0
        for k in MODES:
            path=(D/(task+'.npz') if k=='force_only' else S/'outputs'/(group0+'_rollouts')/(task+'_rollout.npz'))
            assert score(path,read_inputs(S,source),k=='force_only',group0=='weight_all')==row[k]
            info[k+'_sha256']=sha(path)
            a=d[k];g=a['gate']>.5
            for label,mask in m.items():
                if not mask.any():continue
                cur=stats(mask,a,ref,pos)
                details.append(dict(**base,mode=k,segment=label,**cur))
                if label=='full':
                    for field in ('xyz_N','Fz_N','p_mean','gate_rate','recall','open_nonpositive_rate','opened_nonpositive','nonpositive'):
                        line[k+'_'+field]=cur[field]
                    for metric in ('xyz_N','Fz_N','tp','fn'):assert np.isclose(cur[metric],row[k][metric],rtol=1e-10,atol=1e-10)
                if label in ('tagged','quiet','tagged_far','near','unmarked','unmarked_far','other_tagged','far'):
                    line[label+'_n']=cur['frames'];line[k+'_'+label+'_Fz_N']=cur['Fz_N']
                    if label.startswith('unmarked'):line[k+'_'+label+'_opened']=cur['gate_on']
            if len(edges):
                for i,v in zip(edges,row[k]['events']):
                    js=[j for j in range(1,n-2) if g[j-1]!=on[i] and (g[j:j+3]==on[i]).all()]
                    j=min(js,key=lambda r:abs(t[r]-t[i])) if js else None
                    dt=None if j is None else float(1000*(t[j]-t[i]))
                    assert (dt is not None and abs(dt)<=500)==(v['delta_ms'] is not None)
                    if v['delta_ms'] is not None:assert abs(dt-v['delta_ms'])<1e-6
                    events.append(dict(**base,mode=k,event='on' if on[i] else 'off',ref_row=i+1,ref_s=float(t[i]),matched=v['delta_ms'] is not None,
                             matched_ms=v['delta_ms'],nearest_row=j+1 if j is not None else None,nearest_s=t[j] if j is not None else None,
                             nearest_delta_ms=dt))
                for lo,hi in segments(g&~on):
                    ii=np.arange(lo,hi+1)
                    bouts.append(dict(**base,mode=k,side='pre' if lo<edges[0] else 'post',row_from=lo+1,row_to=hi+1,
                        first_s=t[lo],last_s=t[hi],frames=len(ii),far_frames=int(m['far'][ii].sum()),p_mean=mean(a['gate'][ii]),
                        predicted_fz_N=mean(a['force_pred'][ii,2]),abs_current5_mA=mean(abs(y.current5.to_numpy()[ii])),
                        max_arm_speed_rad_s=float(abs(y[['vel1','vel2','vel3','vel4']].to_numpy()[ii]).max())))
            if task=='go_up_stay_400g':
                for label,mask in [('first_third',np.arange(n)<265),('middle_third',(np.arange(n)>=265)&(np.arange(n)<530)),
                      ('last_third',np.arange(n)>=530),('last_3s',t>=t[-1]-3),('high_abs_error',abs(a['force_pred'][:,2]-ref[:,2])>1)]:
                    if mask.any():case_400.append(dict(segment=label,mode=k,start_s=t[mask][0],end_s=t[mask][-1],ref_fz=mean(ref[mask,2]),
                         pred_fz=mean(a['force_pred'][mask,2]),**stats(mask,a,ref,pos)))
            if task=='pick_place_500g':
                for label,idx in [('nominal_on',edges[0]),('quiet_start',np.where(m['quiet'])[0][0]),('quiet_end',np.where(m['quiet'])[0][-1]),
                   ('gate_on',np.where(t==row[k]['events'][0]['gate_s'])[0][0]),('nominal_off',edges[1]),('gate_off',np.where(t==row[k]['events'][1]['gate_s'])[0][0])]:
                    q5.append(dict(event=label,mode=k,row=idx+1,t_s=t[idx],p=a['gate'][idx],pred_Fz=a['force_pred'][idx,2],ref_Fz=ref[idx,2],
                              finger_mm=y.aperture.iloc[idx],I5_mA=y.current5.iloc[idx],I3_mA=y.current3.iloc[idx]))
        for field in ('xyz_N','Fz_N','p_mean','tagged_Fz_N','quiet_Fz_N','tagged_far_Fz_N'):
            if 'rollout_'+field in line:line['M_minus_R_'+field]=line['force_only_'+field]-line['rollout_'+field]
        wide.append(line);art.append(info)
    table('tasks',wide);table('segments',details);table('events',events);table('gate_bouts',bouts);table('hold400',case_400)
    table('pick500',q5);table('artifacts',art)
    a=pd.DataFrame(details);grows=[]
    for lab,groups in dict(weight9=['pick','hold','empty'],loaded7=['pick','hold'],pick4=['pick'],hold3=['hold'],empty2=['empty'],
                           contact6=['contact'],reference6=['reference']).items():
        for (mode,seg),z in a[a.subset.isin(groups)].groupby(['mode','segment']):
            n=int(z.frames.sum());p=int(z.positive.sum());neg=n-p;opened=int(z.gate_on.sum());tp=int(z.tp.sum());fp=int(z.opened_nonpositive.sum())
            grows.append(dict(subset=lab,mode=mode,segment=seg,tasks=len(z),frames=n,
                 xyz_task_N=z.xyz_N.mean(),Fz_task_N=z.Fz_N.mean(),xyz_frame_N=np.average(z.xyz_N,weights=z.frames),
                 Fz_frame_N=z.abs_z_sum_N.sum()/n,p_frame=np.average(z.p_mean,weights=z.frames),opened=opened,
                 positive=p,tp=tp,recall=ratio(tp,p),precision=ratio(tp,opened),unmarked_or_ref=neg,opened_negative=fp,negative_open_rate=ratio(fp,neg)))
    table('groups',grows)
    temp=pd.read_csv(T/'matched_inputs.tsv',sep='\t');aggreg=[]
    for (src,seg,var),q in temp.groupby(['subset','segment','variant']):
        n=int(q.n.sum())
        aggreg.append(dict(subset=src,segment=seg,variant=var,files=len(q),n=n,opened=int(q.opened.sum()),open_rate=q.opened.sum()/n,
                            p_mean=np.average(q.prob,weights=q.n),flip=int(q.flip.sum()),flip_rate=q.flip.sum()/n,xyz_task_N=q.xyz_N.mean()))
    table('matched_totals',aggreg)
    drift={}
    with np.load(S/'outputs/pick_place_500g_measured.npz',allow_pickle=False) as old,np.load(D/'pick_place_500g.npz',allow_pickle=False) as new:
        assert set(old.files)==set(new.files)
        for k in old.files:
            np.testing.assert_array_equal(new[k],old[k]);drift[k]=float(abs(new[k]-old[k]).max())
    df=pd.DataFrame(events)
    verify=dict(revision=REV,per_group={g:dict(tasks=len([r for r in rows if r['group']==g]),steps=sum(r['n'] for r in rows if r['group']==g)) for g in SPEC},
        rows=len(rows),steps=sum(r['n'] for r in rows),gpu_confirmed_logs=len(art),legacy_500g_max_abs=drift,paired_sha256=sha(D/'paired.json'),
        median_author_step_ms=st.median(r['latency_ms'] for r in art),
        valid_events={k:int(df[df['mode']==k].matched.sum()) for k in MODES},
        tagged_error_share_400hold_and_500pick={}, near_edge_error_share_500g={})
    for k in MODES:
        z=a[(a['mode']==k)&(a.segment=='tagged')]
        verify['tagged_error_share_400hold_and_500pick'][k]=z[z.task.isin(['go_up_stay_400g','pick_place_500g'])].abs_z_sum_N.sum()/z.abs_z_sum_N.sum()
        z=a[(a['mode']==k)&(a.task=='pick_place_500g')].set_index('segment')
        verify['near_edge_error_share_500g'][k]=z.loc['tagged_near','abs_z_sum_N']/z.loc['tagged','abs_z_sum_N']
    assert verify['steps']==15037 and len(events)==16 and len(art)==21
    save(E/'paired_check.json',verify);print(json.dumps(verify,indent=2))
    shutil.copyfile(D/'paired.json',RAW/'paired.json')
if __name__=='__main__':main()
