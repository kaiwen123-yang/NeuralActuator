"""R4. Build comparisons from completed, separately evaluated model families. No paper values enter local scores."""
import json,sys,csv,math
from pathlib import Path
from statistics import fmean
from inventory import KIT,tab,save
from metrics import COUNTS
def read(file):
    with file.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def load(group,path):
    rows=[r for r in read(path/'tasks.tsv') if r['group']==group]
    assert len([r for r in rows if r['window']=='full'])==COUNTS[group]
    lookup={(r['task'],r['window']):r for r in rows}
    assert len(lookup)==len(rows)
    return lookup
def score(v,k):
    x=v.get(k,'NA')
    if x in ('','NA',None):return None
    x=float(x)
    if not math.isfinite(x) or x<0:raise ValueError(k)
    return x
def mean(group,table,k,w='full',which='all'):
    a=[score(v,k) for (t,h),v in table[group].items() if str(w)==h and
       (which=='all' or (which=='payload' and 'no_force' not in t) or (which=='contact' and not t.endswith('_ref')))]
    return fmean(a) if a and None not in a else None
def report(run,roots,extra,dest):
    from remaining import MAIN
    assert (run/'R1_summary.json').exists()
    r1=KIT/'reports/phase1/r1'
    paths={'R1':{},'R2':{}}
    choices=[]
    for group,(chain,job,variant) in MAIN.items():
        entries=json.loads((roots[chain]/'checkpoints.json').read_text())
        e,=[x for x in entries if x['job']==job and x['variant']==variant]
        assert e['tasks']==COUNTS[group] and e['variant']==variant
        assert e['selection']==('best_train' if group=='motor_condition' else 'best_test')
        choices.append(dict(group=group,job=job,variant=variant,original_selection=e['selection'],
                            original_sha256=e['sha256'],parent_sha256=e.get('parent_sha256')))
        paths['R1'][group]=r1
        paths['R2'][group]=roots[chain]/job/variant
    data={s:{g:load(g,path) for g,path in v.items()} for s,v in paths.items()}
    cells=[]
    for g in MAIN:
        a,b=[family[g] for family in data.values()]
        assert set(a)==set(b)
        for key,v in a.items():
            assert v['n']==b[key]['n']
            for field in ['arm_deg','finger_mm','jaw_deg','xyz_N','Fz_N',*[f'J{i}_deg' for i in range(1,8)]]:
                y=score(v,field)
                if y is None:continue
                z=score(b[key],field)
                assert z is not None
                cells.append(dict(group=g,task=key[0],window=key[1],n=v['n'],metric=field,R1=y,R2=z,
                         R2_minus_R1=z-y))
    assert sum(len(x) for x in data['R2'].values())==212
    dest.mkdir(parents=True,exist_ok=False)
    tab(dest/'all_cells.tsv',cells);tab(dest/'selection.tsv',choices)
    by={(r['task'],r['window'],r['metric']):r for r in cells if r['group']!='motor_condition'}
    paper=read(r1/'paper_cells.tsv')
    for x in paper:
        key=x['task'],x['window'],x['metric']
        if x['table'] in ('3','4','5','9','10') and x['status']!='unavailable':
            hit=by[key]
            assert math.isclose(hit['R1'],float(x['local_r1']),abs_tol=1e-7)
            x['R2']=hit['R2']
            for k in ('R2',):
                x[k+'_minus_paper']=x[k]-float(x['published'])
    tab(dest/'paper.tsv',paper)
    def cond(family):
        base=paths[family]['motor_condition']
        if family=='R1':base=base/'official'
        return json.loads((base/'motor_condition_eval.json').read_text())['CLASSIFICATION_J3']
    cls={s:cond(s) for s in paths};save(dest/'j3.json',cls)
    summary=[]
    def add(name,group,metric,pub,release,w='full',subset='all'):
        vals={s:mean(group,t,metric,w,subset) for s,t in data.items()}
        assert all(v is not None for v in vals.values())
        summary.append((name,pub,release,*vals.values()))
    for h,value in [(100,'0.12'),(300,'0.08'),(600,'0.11')]:
        add(f'V · 载荷三维力 {h} 步，N','weight_all','xyz_N',value,'—',h,'payload')
    add('载荷全程 Fz，N','weight_all','Fz_N','—','0.310','full','payload')
    tracked=[]
    for s in paths:
        vals=read(paths[s]['weight_all']/'payload.tsv')
        x=[score(r,'tagged_z_mae_N') for r in vals if int(r['tagged'])>0]; assert len(x)==7
        tracked.append(fmean(x))
    summary.append(('载荷仅持物标签 Fz，N','—','—',*tracked))
    add('IV · 六向与参考 500 步，N','force_sensor','xyz_N','0.23','—',500)
    add('六向接触全程，N','force_sensor','xyz_N','—','0.49','full','contact')
    add('IX · Franka 100 步，N','franka_lift_hold','xyz_N','0.34','—',100)
    add('Franka 全程，N','franka_lift_hold','xyz_N','—','0.41')
    add('X · SO-101 全程，N','so101_weight','xyz_N','0.22 (XIV)','0.22')
    add('XIV · OMX 固定夹爪臂角全程，°','no_load_no_gripper','arm_deg','0.30','0.30')
    for name,key,orig,pub in [('准确率','accuracy','0.910','1.000'),('精确率','precision','0.845','1.000'),
                              ('召回率','recall','0.962','1.000'),('AUC','auc_roc','0.95','1.000')]:
        summary.append(('XI · J3 '+name,orig,pub,*(cls[s][key] for s in data)))
    from remaining import EXTRA
    supplementary=[]
    for group,filename in EXTRA.items():
        sub=extra/group
        model=json.loads((sub/'model.json').read_text())
        assert model['checkpoint']==filename and model['variant']=='raw'
        rows=[x for x in read(sub/'tasks.tsv') if x['window']=='full']
        assert len(rows)==model['tasks']=={'weight_all':9,'pick_place':5,'so101_extended':10}[group]
        assert len({x['task'] for x in rows})==len(rows)
        supplementary.append(dict(group=group,tasks=len(rows),sha256=model['sha256'],
                                  xyz_N=fmean(score(x,'xyz_N') for x in rows)))
    tab(dest/'supplementary.tsv',supplementary)
    lines=['# R4 · 第一阶段原始离线实验汇总','',
           '本报告分别列出论文、发布说明、R1 发布权重复算与 R2 原配置训练。R3-R 仅含补充发布模型。未公开的实验与实机项目按材料和设备情况单列。分组计分通过不等于整篇论文通过。','',
           '| 指标 | 论文 | 发布说明 | 本机 R1 | 原配置 R2 |','|---|---:|---:|---:|---:|']
    for name,pub,release,a,b in summary:lines.append(f'| {name} | {pub} | {release} | {a:.5f} | {b:.5f} |')
    lines+=['','## R3-R 原作者补充发布权重','']
    for item in supplementary:
        lines.append(f"- {item['group']} 共 {item['tasks']} 条，三维力全程任务等权平均 {item['xyz_N']:.5f} N。")
    lines+=['','[选模与哈希](selection.tsv) · [任务与窗口](all_cells.tsv) · [逐格对照](paper.tsv) · [J3](j3.json) · [补充发布模型](supplementary.tsv)','',
        '原有测试选模和早停保留。表 III、IV、V、IX、X 给出与两组实测的数值偏差，status 表示 R1 与原文显示精度的比较。长度不足不补值。','',
        '## 原始实验逐表清单','',
        '[表 I 至 XV 和附录](../../reproduction/tables.md) · [遗留问题](../../reproduction/issues.md) · [阶段验收](../../reproduction/acceptance.md)','',
        '本报告只计原始离线任务。原设备实验、PiPER H 电脑实测和 NX 部署需要各自独立的运行记录和用户安排。不会因报告生成而启动实机、修正研究或创新。','']
    (dest/'README.md').write_text(chr(10).join(lines))
    print('R4 original-only cross-check',len(cells),'cells')
