"""Render an offline report from the audited branch snapshot. No network or scheduler."""
import csv, json, sys, statistics, re, subprocess, html
from pathlib import Path
from datetime import timezone, timedelta, datetime
from compare_runs import read,j,R1,F21,OUT,ROOT
from release_eval import git,save,tab

GH='https://github.com/kaiwen123-yang/NeuralActuator'
UP='https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/'
PAPER='https://arxiv.org/html/2607.11734v2'
PERSONAL='codex/personal-offline-reproduction'
CODE={'weight_all':'R1-W 载荷','force_sensor':'R1-S 六向测力','no_load_no_gripper':'R1-F 固定夹爪空载',
     'no_load_with_gripper':'R1-G 活动夹爪空载','motor_condition':'R1-M 第三轴工况',
     'so101_weight':'R1-O SO-101 六项','franka_lift_hold':'R1-P Franka 举持'}
EXTRA={'weight_all':'R3-R 普通载荷','pick_place':'R3-R 抓放专用','so101_extended':'R3-R SO-101 扩展'}
LABEL={'weight_all':'载荷首训','weight_all_ft1':'载荷第一轮微调','weight_all_ft2':'载荷第二轮微调',
 'no_load_no_gripper_ft':'固定夹爪迁移微调','force_sensor':'六向外力感知','no_load_no_gripper':'空载固定夹爪',
 'no_load_with_gripper':'空载活动夹爪','motor_condition':'第三轴工况分类','franka_lift_hold':'Franka 首训',
 'franka_lift_hold_ft1':'Franka 第一轮微调','franka_lift_hold_ft2':'Franka 第二轮微调',
 'so101_weight':'SO-101 六任务','lift_hold':'举持子集','pick_place':'抓放子集',
 'so101_extended':'SO-101 十任务','so101_extended_ft':'SO-101 扩展微调'}
STATES={'A':'官方代码与资产可直接执行','B':'官方发布模型已复算','C':'全部或部分可按原文重建','D':'需自训练',
        'E':'需实机或测量设备','F':'缺原始材料','G':'指定子项通过验收','H':'已运行且有差异'}
NUM='I II III IV V VI VII VIII IX X XI XII XIII XIV XV 16 17 18 19 20 21'.split()
def portal(p,ref=PERSONAL):
    return f'{GH}/blob/{ref}/{p}'

def clean(r):
    return {k:(None if v in ('NA','') else v) for k,v in r.items()}

def series(path,field):
    # Exact logged scalar values at original steps, with validation missing where not run.
    vals=[]
    for r in read(path):
        if r.get('Loss/Train_Total',r.get('loss')) in ('NA',''):continue
        val=r.get('Loss/Val_Total',r.get('val'))
        vals.append([int(r[field]),float(r.get('Loss/Train_Total',r.get('loss'))),None if val in ('NA','') else float(val)])
    assert vals and all(x[0]<y[0] for x,y in zip(vals,vals[1:]))
    return vals

def full_records(base,names,platform,source,tag):
    rows=[]
    for group,label in names.items():
        agg=next(x for x in read(base/'means.tsv') if x['group']==group and x['window']=='full' and x['subset']=='all')
        file='tasks.tsv'
        samples=[clean(r) for r in read(base/file) if r['group']==group and r['window']=='full']
        gates=[r for r in read(base/'gate.tsv') if r['group']==group and r['task']!='POOL']
        counts={k:sum(int(r[k]) for r in gates) for k in ['tn','fp','fn','tp']} if gates else None
        assert len(samples)==int(agg['tasks'])
        if counts: assert sum(counts.values())==int(agg['steps'])
        rows.append(dict(platform=platform,label=label,kind=tag,group=group,mean=clean(agg),tasks=samples,
            gate=counts,link=source+file))
    return rows

def markdown(m):
    intro=['# NeuralActuator 论文复现矩阵','',
        '原文采用 [arXiv 2607.11734v2](https://arxiv.org/html/2607.11734v2)，Dou 等，2026，CC BY 4.0。中文释义、统计和差值为本项目整理。'+
        ' [完整 TSV](matrix.tsv) · [逐格明细](cells.tsv) · [程序与材料](README.md)','',
        '每项保留 20 个核查字段。差值为项目减论文，关节角为度，单指位移为毫米，力为牛顿，百分数相减用百分点。'+
        '程序输出、显示精度一致、完整实验验收分别记录。中途检查点只作诊断。G 在本矩阵仅用于表 XI 三项传统分类器的 12 个指标。','',
        ' · '.join(k+' '+v for k,v in STATES.items()),'','| 编号 | 实验 | 分类 | 记录 |','|---|---|---|---|']
    for r in m:
        intro.append(f"| [{r['编号']}]({PAPER}#{r['锚点']}) | {r['项目']} | {r['分类']} | [{r['进展']}]({r['证据']}) |")
    for r in m:
        intro.extend(['',f"## {r['编号']}　{r['项目']}",'',f"**{r['分类']} · {r['进展']}**　[论文]({PAPER}#{r['锚点']}) · [证据]({r['证据']})",
                    '',r['独立重建或统计'],'','| 核查项 | 具体内容 |','|---|---|'])
        for i,(k,v) in enumerate(list(r.items())[7:],1):intro.append(f'| {i}　{k} | {v} |')
    (OUT/'matrix.md').write_text('\n'.join(intro)+'\n')

def build(work):
    audit=j(OUT/'crosscheck/status.json')
    dev=work/'reports/dev2'
    refs={r['branch']:r for r in audit['refs']}
    devsha=refs['codex/dev2-native-20261210']['commit']
    server=refs['codex/server96-original-reproduction']
    # Rebuilding an old report remains possible after remote branches advance.
    for rel in ('r1/tasks.tsv','r1/means.tsv','r1/gate.tsv','r1/latency.json','review-20261210/weight-final/learning.tsv',
                'review-20261210/direct/tasks.tsv','dev2-20261211-pm/loss.tsv','dev2-20261211-pm/latest/table-xi.tsv'):
        assert git(ROOT,'hash-object','--no-filters',str(dev/rel))==git(ROOT,'rev-parse',devsha+':reports/dev2/'+rel),rel
    assert git(ROOT,'rev-parse',server['commit']+':reports/server96/r1')==git(ROOT,'rev-parse','420845f:reports/server96/r1')
    devpath=portal('reports/dev2/',devsha)
    mine=portal('reports/personal/')
    old=portal('reports/phase1/',refs['main']['commit'])
    d=dict(paper=PAPER,gh=GH,mine=mine,old=old,dev=devpath,up=UP,states=STATES,nums=NUM,
           server=portal('reports/server96/',server['commit']),refs=list(refs.values())[:3],
           verified=audit['verified_chains'],verifiedJobs=audit['verified_jobs'],labels=LABEL,
           jobs=[clean(x) for x in read(OUT/'crosscheck/jobs.tsv')],matrix=read(OUT/'matrix.tsv'),
           cells=[clean(x) for x in read(OUT/'cells.tsv')],grad=read(OUT/'gradient/gradients.tsv'),
           fifth=read(OUT/'comparison/table_V.tsv'),diff=read(OUT/'comparison/platform.tsv'),
           xi=read(OUT/'baselines/xi/cells.tsv'),base=read(OUT/'baselines/vii/cells.tsv'),
           r2=read(OUT/'w1_inspection/summary.tsv'),motor=read(dev/'dev2-20261211-pm/latest/table-xi.tsv'),
           timings=read(OUT/'architecture/latencies.tsv'),configs=read(ROOT/'reports/phase1/r0/training.tsv'),
           files=read(OUT/'architecture/models.tsv'),packing=j(OUT/'materials/packing.json'),
           wx=read(OUT/'r3r/windows.tsv'),official=read(OUT/'r3r/all_official_windows.tsv'),
           direct=read(F21/'tables/tasks.tsv'),summary=j(OUT/'r3r/run.json'),
           curves=[series(F21/'tables/r2_training.tsv','step'),series(dev/'review-20261210/weight-final/learning.tsv','epoch'),
                   series(dev/'dev2-20261211-pm/loss.tsv','step')],
           runs=full_records(R1,CODE,'个人电脑',old+'r1/','R1')+full_records(OUT/'r3r',EXTRA,'个人电脑',mine+'r3r/','R3-R')+
                full_records(dev/'r1',CODE,'第二平台',devpath+'r1/','R1'))
    d54=work/'s-420845f/reports/server96/r1'
    d['three']=j(OUT/'comparison/three_hosts.json')
    d['serverMeans']=read(d54/'weight_all/means.tsv')
    d['serverActivity']=audit['server96_inputs'].get('activity',{})
    server_milestones=git(ROOT,'show',server['commit']+':reports/server96/r2/W1/milestones.tsv')
    d['milestones']=list(csv.DictReader(server_milestones.splitlines(),delimiter='\t'))
    d['traces']=read(OUT/'baselines/fig10/reference/trace.tsv')
    for group in ('weight_all','force_sensor'):
        d['runs']+=full_records(d54/group,{group:CODE[group]},'96 GB 服务器',d['server']+'r1/'+group+'/','R1')
    d['direct']=[dict(platform='个人电脑',task=x['task'],n=x['n'],xyz=x['force_only_xyz_N'],z=x['force_only_Fz_N'],
                      link=old+'supplement_20261210/tables/tasks.tsv') for x in d['direct']]+[
                  dict(platform='第二平台',task=x['task'],n=x['n'],xyz=x['xyz_N'],z=x['Fz_N'],
                      link=devpath+'review-20261210/direct/tasks.tsv') for x in read(dev/'review-20261210/direct/tasks.tsv')]
    for item in d['matrix']:
        path=(OUT/item['证据']).resolve()
        assert path.is_file() and len(item)==27 and set(item['分类'])<=set(STATES)
        item['证据']=portal(path.relative_to(ROOT).as_posix())
    markdown(read(OUT/'matrix.tsv'))
    assert len(d['jobs'])==len(d['configs'])==16 and len(d['runs'])==19
    assert len(d['cells'])==1405 and not audit['errors']
    template=(ROOT/'personal/report.html').read_text()
    template=template.replace('@@SERVER@@',(OUT/'server_note.txt').read_text().strip())
    payload=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    assert template.count('@@DATA@@')==1
    (OUT/'index.html').write_text(template.replace('@@DATA@@',payload))
    print('HTML size', (OUT/'index.html').stat().st_size, 'matrix',len(d['matrix']), 'curves',list(map(len,d['curves'])))

if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
