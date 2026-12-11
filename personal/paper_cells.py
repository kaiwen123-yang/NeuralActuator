"""Numerical crosswalk. References from Dou et al., arXiv:2607.11734v2, CC BY 4.0.
No model takes reference data as input. None indicates a missing value, never an imputed score.
"""
import re, sys
from pathlib import Path
from compare_runs import read,j,R1,OUT
from release_eval import tab,save

def tables(path):
    text=path.read_text()
    raw=re.split(r'(?m)^(?:S[34]|A0)\.T(\d+)\s+',text)
    blocks={int(n):[line.split('|') for line in s.splitlines() if '|' in line] for n,s in zip(raw[1::2],raw[2::2])}
    assert set(blocks)==set(range(1,22))
    return blocks


def scalar(x):
    if x in [None,'NA','', '–']: return None
    return float(str(x).replace(',','').replace('%','').replace('M',''))


def main(rec):
    b=tables(rec/'tables.txt')
    c=[]
    def put(n,task,w,key,ref,actual=None,source='未运行',trained=None,subtype=''):
        y=scalar(ref)
        x=scalar(actual)
        a=scalar(trained)
        c.append(dict(table=n,task=task,window=w,metric=key,paper=y,measured=x,
                 delta=None if x is None or y is None else x-y,source=source,
                 self_snapshot=a,snapshot_delta=None if a is None or y is None else a-y,
                 note=subtype))
    def row(n,task,ws,values,keys,variant=''):
        assert len(values)==len(ws)*len(keys),(n,task,values)
        for i,w in enumerate(ws):
            for k,v in zip(keys,values[i*len(keys):(i+1)*len(keys)]):
                existing=[x for x in c if x['table']==n and str(x['window'])==str(w) and x['metric']==k and x['task']!='Avg']
                if task=='Avg' and existing and all(x['measured'] is not None for x in existing):
                    put(n,task,w,k,v,sum(x['measured'] for x in existing)/len(existing),'R1 各任务等权')
                else:
                    put(n,task,w,k,v,subtype=variant)
    d=j(OUT/'materials/dataset.json')['groups']
    actual=[d['force_unlabeled']['span_s'],d['weight']['span_s']+d['force_sensor']['span_s'],d['motor_condition']['span_s']]
    for name,ref,a in zip(['自由','带力','工况','总计'],[34.15,46.24,14.13,94.52],actual+[sum(actual)]):
        put(1,name,'all','minutes',ref,a/60,'CSV 路径时长','NA','分配集合有差异')
    for x in read(OUT/'gradient/gradients.tsv'):
        for k in ('ctrl_l2','theta_l2','cos128'):
            put(2,'梯度',x['H'],k,x['v2_'+k],x[k],'paper_reconstruction',subtype='固定诊断样本，原批次未知')
    for r in read(R1/'paper_cells.tsv'):
        n=int(r['table'])
        if n==11:continue
        put(n,r['task'],r['window'],r['metric'],r['published'],r['local_r1'],
            'R1' if r['local_r1']!='NA' else '裁剪后不足窗口',subtype=r['status'])
    fields=['J1_deg','J2_deg','J3_deg','J4_deg','finger_mm','xyz_N']
    for n,ws,ks in [(3,[100,300,600],fields[:-1]),(4,[100,300,500],fields),(5,[100,300,600],fields),(9,[100,500],['xyz_N'])]:
        row(n,'Avg',ws,b[n][-1][1:],ks)
    for r in b[6][2:]:row(6,r[0],[100,300,600],r[1:],fields)
    for r in read(OUT/'baselines/vii/cells.tsv'):
        put(7,r['method']+'/'+r['task'],100,'xyz_N',r['paper_N'],r['result_N'],r['kind'])
    for r in b[8][3:]:
        if len(r)==1: continue
        assert len(r)==37,r
        label=r[0] if r[0]=='Avg' else r[0]+('_contact' if len([z for z in c if z['table']==8])<216 else '_ref')
        row(8,label,[100,300,500],r[1:],[f'{k}_{cond}' for k in fields for cond in ('before','after')])
    for r in read(OUT/'baselines/xi/cells.tsv'):
        m=r['metric']
        snap=(1 if m=='auc_roc' else 100) if r['method']=='ours' else None
        put(11,r['method'],r['unit'],m+('_percent' if m!='auc_roc' else ''),r['paper'],r['local'],
            '作者程序 + 独立复算',snap,'仅网络有 dev2 best_train raw 中途快照')
    put(12,'OMX','forward','FLOPs_M',5.46,source='作者计数方法未知',subtype='JAX CPU 图成本估计单列')
    for r in b[13][1:]:
        for k,val in zip(['position','position_force'],r[1:]):
            put(13,r[0],40,k+'_percent',val,source='等待实机')
    for key,val in [('omx_arm_mean_deg',.49),('omx_worst_joint_deg',.64),('so_worst_joint_deg',1.53),('so_force_N',.38)]:
        put(14,'residual','full',key,val)
    for name,key,ref in [('OMX implicit','worst_cell_deg',.88),('OMX implicit','all_xyz_N',.06),
                         ('OMX explicit','worst_cell_deg',1.33),('OMX explicit','all_xyz_N',.08),
                         ('SO explicit','worst_cell_deg',6.9),('SO explicit','all_xyz_N',.33)]:
        put(14,name,'full',key,ref,subtype='三随机种子，原范围见矩阵')
    put(14,'SO implicit','full','all_xyz_N',.22,next(x['measured'] for x in c if x['table']==14 and x['metric']=='so_force_N'),'R1-O',subtype='同一公开检查点，与 direct 部分重复')
    for r in b[15][1:4]:row(15,r[0],[500],r[1:],fields)
    for r in read(OUT/'materials/appendix_A.tsv'):
        for ref,val,k in [('ref_frames','frames','frames'),('ref_s','span_s','duration_s')]:
            put(int(r['table']),r['task'],'all',k,r[ref],r[val],'CSV 时间戳' if r[val]!='NA' else '缺 100 g 数据')
    for r in b[18][1:]:
        for k,v in zip(('mean_IoU','std_IoU'),r[1:]):put(18,r[0].split(' (')[0],6,k,v)
    for key,val in [('iterations',1845),('total_s',180.23)]:put(19,'联合优化',6,key,val)
    for r in read(OUT/'architecture/appendix_D.tsv'):
        if r['constructor']=='trainer_fallback':continue
        put(20,r['arch'],'build','params_M',r['paper_params_M'],int(r['count'])/1e6,'作者模型构造',subtype=r['constructor'])
    # These are explicitly interim, never a complete W1 or W3 result.
    folder=OUT/'w1_inspection/1700-raw'
    score={(r['task'],r['window']):r for r in read(folder/'windows.tsv')}
    for r in read(folder/'means.tsv'):
        if r['subset']=='loaded':
            score['Avg',r['window']]=r
    for r in c:
        if r['table']==5:
            x=float(score[r['task'],str(r['window'])][r['metric']])
            r['self_snapshot']=x
            r['snapshot_delta']=x-r['paper']
            r['note']+=' / W1 1700 raw interim only'
    keys=[(r['table'],r['task'],str(r['window']),r['metric']) for r in c]
    assert len(set(keys))==len(keys)
    c.sort(key=lambda r:r['table'])
    tab(OUT/'cells.tsv',c)
    summary={str(n):dict(entries=len(lst),values=sum(x['measured'] is not None for x in lst)) for n in range(1,21)
             for lst in [[r for r in c if r['table']==n]]}
    assert all(r['entries'] for r in summary.values())
    save(OUT/'cell_index.json',summary)
    print(len(c),summary)


if __name__=='__main__':
    main(Path(sys.argv[1]))
