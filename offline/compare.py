"""Match published arXiv v2 cells to existing test scores. This never creates measurements."""
import csv, json, re, sys, hashlib
from pathlib import Path
from statistics import fmean
from bs4 import BeautifulSoup
from inventory import tab,save
def match(html,r1):
    soup=BeautifulSoup(html.read_bytes(),'html.parser')
    for m in soup.select('math'):m.replace_with(m.get('alttext',''))
    tables={int(t['id'].split('.T')[-1]):[[' '.join(' '.join(c.stripped_strings).split()) for c in tr.find_all(['td','th'])]
           for tr in t.select('tr')] for t in soup.select('figure.ltx_table')}
    assert all(n in tables for n in range(1,22))
    data=list(csv.DictReader((r1/'tasks.tsv').open(),delimiter='\t'))
    bykey={(v['group'],v['task'],v['window']):v for v in data}
    cells=[]
    def row(num,task,w,name,reference,actual,source='paper'):
        pct=reference.endswith('%')
        ref=reference.rstrip('%')
        dec=len(ref.split('.')[1]) if '.' in ref else 0
        r=float(ref)
        v=float(actual)*(100 if pct else 1) if actual is not None else None
        status='unavailable' if v is None else ('within_display_precision' if abs(v-r)<=.5*10**(-dec)+1e-9 else 'different')
        cells.append(dict(reference=source,table=num,task=task,window=w,metric=name+('_percent' if pct else ''),
                          published=ref,local_r1=v,local_minus_published=None if v is None else v-r,status=status))
    omx=['J1_deg','J2_deg','J3_deg','J4_deg','finger_mm']
    def one(num,group,task,values,windows,fields):
        assert len(values)==len(windows)*len(fields),(num,task,values)
        for i,w in enumerate(windows):
            measured=bykey.get((group,task,str(w)))
            if measured is None:assert num==9 and w==500
            for j,k in enumerate(fields):
                row(num,task,w,k,values[i*len(fields)+j],None if not measured else measured[k])
    for a in tables[3][2:-1]:
        task=a[0].replace('go_up_stay_still','go_up_and_stay_still').replace('joint_sweep_','joint_sweep_motor1')
        one(3,'no_load_with_gripper' if task in ['joint_sweep_motor15','pick_place_empty'] else 'no_load_no_gripper',
            task,a[1:],[100,300,600],omx)
    ref=False
    for a in tables[4][2:-1]:
        if len(a)==1:
            ref='Reference' in a[0];continue
        task=a[0].lower().replace(' +','_plus').replace(' -','_minus')+('_ref' if ref else '')
        one(4,'force_sensor',task,a[1:],[100,300,500],omx+['xyz_N'])
    for i,a in enumerate(tables[5][2:-1]):
        task=('go_up_stay_' if i<3 else 'pick_place_')+a[-19].replace(' ','')
        one(5,'weight_all',task,a[-18:],[100,300,600],omx+['xyz_N'])
    for a in tables[9][1:-1]:one(9,'franka_lift_hold',a[0].replace(' ',''),a[1:],[100,500],['xyz_N'])
    for a in tables[10][2:]:
        for i,name in enumerate(('go_up_and_stay_still','pick_and_place')):
            one(10,'so101_weight',name+'_'+a[0].replace(' ',''),a[1+6*i:7+6*i],[500],omx[:4]+['J5_deg','xyz_N'])
    motor=json.loads((r1/'official/motor_condition_baseline.json').read_text())
    for a,k in zip(tables[11][1:],('accuracy','precision','recall','auc_roc')):
        for ref,method in zip(a[1:],('threshold','svm','random_forest','ours')):
            v=(motor['ours'] if method=='ours' else motor['baselines'][method])[k]
            row(11,method,'frame' if method=='ours' else '64',k,ref,v)
    lat=json.loads((r1/'latency.json').read_text())
    b1,b32,_=lat['results']
    for name,ref,actual in [('parameters_M','1.44',lat['parameters']/1e6),('param_MiB','5.50',lat['param_MiB']),
        ('mean_ms','0.25',b1['mean_ms']),('p95_ms','0.31',b1['p95_ms']),('sync_b1_Hz','4019',b1['sync_samples_s']),
        ('sync_b32_Hz','10992',b32['sync_samples_s'])]:
        row(12,'OMX','forward',name,ref,actual)
    def values(group,k,w='full',where=lambda r:True):
        return [float(v[k]) for v in data if v['group']==group and v['window']==str(w) and where(v)]
    def mean(group,k,*args):return fmean(values(group,k,*args))
    nog='no_load_no_gripper';so='so101_weight';fr='franka_lift_hold'
    worst=max(mean(nog,k) for k in omx[:4])
    soj=omx[:4]+['J5_deg','jaw_deg']
    so_worst=max(mean(so,k) for k in soj);so_cell=max(max(values(so,k)) for k in soj)
    for k,ref,v in [('omx_arm_mean_deg','0.30',mean(nog,'arm_deg')),('omx_worst_joint_deg','0.39',worst),
                ('so_worst_joint_deg','1.52',so_worst),('so_force_N','0.22',mean(so,'xyz_N'))]:
        row(14,'direct','full',k,ref,v)
    row(14,'SO implicit','full','worst_cell_deg','2.50',so_cell)
    for k,ref in zip(omx+['xyz_N'],tables[15][-1][1:]):row(15,'transformer',500,k,ref,mean('force_sensor',k,500))
    # Reference figures transcribed independently from the frozen public README.
    def pub(group,k,ref,v):row('README',group,'full',k,ref,v,'release')
    for group,refs in [(nog,'0.13 0.39 0.31 0.39'),('no_load_with_gripper','0.26 0.40 0.48 0.61 0.28'),
            ('weight_all','0.41 0.49 0.59 0.63 0.12'),('force_sensor','0.82 1.00 1.03 0.95 0.09')]:
        for k,ref in zip(omx,refs.split()):pub(group,k,ref,mean(group,k))
    loaded=lambda v:'no_force' not in v['task']
    contact=lambda v:not v['task'].endswith('_ref')
    for k,refs in [('xyz_N',['0.005','0.231']),('Fz_N',['0.014','0.692','0.310'])]:
        v=values('weight_all',k,'full',loaded)
        for n,ref,fn in zip(('min','max','avg'),refs,(min,max,fmean)):pub('weight_all',n+'_loaded_'+k,ref,fn(v))
    for group,refs,where in [('force_sensor',['0.44','0.57','0.49'],contact),(so,['0.14','0.30','0.22'],lambda v:True),
                            (fr,['0.34','0.47','0.41'],lambda v:True)]:
        for n,ref,fn in zip(('min','max','avg'),refs,(min,max,fmean)):
            pub(group,n+'_xyz_N',ref,fn(values(group,'xyz_N','full',where)))
    pub(so,'worst_joint_deg','1.52',so_worst);pub(so,'worst_cell_deg','2.50',so_cell)
    for k,ref in zip(('accuracy','precision','recall','auc_roc'),('100.0%','100.0%','100.0%','1.000')):
        pub('motor_condition',k,ref,motor['ours'][k])
    tab(r1/'paper_cells.tsv',[x for x in cells if x['reference']=='paper'])
    tab(r1/'release_cells.tsv',[x for x in cells if x['reference']=='release'])
    summary={}
    for key in dict.fromkeys(c['table'] for c in cells):
        rows=[x for x in cells if x['table']==key]
        summary[str(key)]={s:sum(r['status']==s for r in rows) for s in ('within_display_precision','different','unavailable')}
        if key in (3,4,5,9,10,11):assert len(rows)=={3:150,4:216,5:126,9:10,10:36,11:16}[key]
    save(r1/'comparison.json',dict(paper='https://arxiv.org/html/2607.11734v2',
       release='https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md',
       rule='Absolute difference up to half a unit of last displayed decimal. Selected task cells, excluding duplicate averages.',counts=summary))
    print(summary)
if __name__=='__main__':match(*(Path(s) for s in sys.argv[1:]))
