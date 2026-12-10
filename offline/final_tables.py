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
def report(run,roots,hold,dest):
    from remaining import MAIN
    assert (run/'R1_summary.json').exists()
    r1=KIT/'reports/phase1/r1'
    paths={'R1':{},'R2':{},'R3-I':{}}
    choices=[]
    for group,(chain,job,variant) in MAIN.items():
        entries=json.loads((roots[chain]/'checkpoints.json').read_text())
        e,=[x for x in entries if x['job']==job and x['variant']==variant]
        independent=json.loads((hold/group/'model.json').read_text())
        assert e['tasks']==independent['tasks']==COUNTS[group] and independent['variant']==variant
        assert e['sha256']!=independent['sha256']
        choices.append(dict(group=group,job=job,variant=variant,original_selection=e['selection'],
                  original_sha256=e['sha256'],control_selection='validation rollout',control_sha256=independent['sha256']))
        paths['R1'][group]=r1
        paths['R2'][group]=roots[chain]/job/variant
        paths['R3-I'][group]=hold/group
    data={s:{g:load(g,path) for g,path in v.items()} for s,v in paths.items()}
    cells=[]
    for g in MAIN:
        a,b,c=[family[g] for family in data.values()]
        assert set(a)==set(b)==set(c)
        for key,v in a.items():
            assert v['n']==b[key]['n']==c[key]['n']
            for field in ['arm_deg','finger_mm','jaw_deg','xyz_N','Fz_N',*[f'J{i}_deg' for i in range(1,8)]]:
                y=score(v,field)
                if y is None:continue
                z=score(b[key],field);w=score(c[key],field)
                assert z is not None and w is not None
                cells.append(dict(group=g,task=key[0],window=key[1],n=v['n'],metric=field,R1=y,R2=z,
                         independent=w,independent_minus_R2=w-z))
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
            x['R2']=hit['R2'];x['independent']=hit['independent']
            for k in ('R2','independent'):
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
    lines=['# R4 · NeuralActuator 第一阶段离线复现报告','',
           '七组公开模型、原配置训练和独立对照均已逐组评分。下表按实际产物计算。每一列的模型、选模规则和可测窗口见[模型清单](selection.tsv)与[全部对照](all_cells.tsv)。',
           '','| 指标 | 论文 | 发布说明 | 本机 R1 | 原配置 R2 | 独立 R3-I |','|---|---:|---:|---:|---:|---:|']
    for name,pub,release,a,b,c in summary:lines.append(f'| {name} | {pub} | {release} | {a:.5f} | {b:.5f} | {c:.5f} |')
    lines+=['','## 可比性','',
        'R2 以原作者训练程序的测试评估参与选模，工况读取训练损失最优的权重。R3-I 从头训练，用验证轨迹选模，独立计分前冻结各阶段权重。Franka 排除重复、重划验证集，改用记录命令同步输入。力和门控监督已对齐当前帧。各项改变同时存在，不能单独归因。',
        '','[逐单元比较](paper.tsv)覆盖表 III、IV、V、IX、X 的对应条目。表 IX 的 500 步在原裁剪下缺失。单元格 status 只比较论文与 R1。表 XI 另见 [J3 各项计数](j3.json)。',
        '','## 各表与附录','']
    initial=(KIT/'reports/phase1/README.md').read_text()
    part=initial[initial.index('| 表号 |'):initial.index('## 实机迁移判断')]
    part=part.replace('(r0/','(../../r0/').replace('本轮结论','初始 R0 / R1 核验与缺口')
    lines+=[part,'','## 实机迁移判断','',
        '本机已经具备运行原平台离线训练与评估的条件。R3-I 的留出集仍来自各平台既有命令轨迹。原机实物验证、100 g 示教和 BC 等未公开条件不能用重写方案填充。低速时段与载荷标签不能证明物体已经离桌。现阶段仅支持规划 PiPER H 的数据与标定验证，不具备直接迁移权重或运动控制的证据。停止在离线阶段，等待实机安排。','']
    (dest/'README.md').write_text('\n'.join(lines))
    print('R4 cross-check',len(cells),'cells')
