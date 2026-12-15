"""Rebuild a Chinese progress report from collected evidence. Does not change a training record."""
from common import *
import statistics
OUT=KIT/'reports/server96'
def fmt(a):
    if a is None:return '—'
    if isinstance(a,float):return f'{a:.5g}'
    return str(a)
def recorded_hash(p):
    # A Windows checkout can materialize the same Git JSON with CRLF.
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def render():
    config=read(OUT/'r0/jobs.json')
    manifest={k:read(OUT/'r2'/k/'manifest.json') if (OUT/'r2'/k/'manifest.json').exists() else {} for k in JOBS}
    progress={k:read(OUT/'r2'/k/'progress.json') if (OUT/'r2'/k/'progress.json').exists() else {} for k in JOBS}
    fu=OUT/'parallel/fu-20261214'
    events=read(fu/'closed.json')['jobs'] if (fu/'closed.json').exists() else {}
    closed={k:v for k,v in events.items() if k in ('F1','U1') and v['status']=='operator_interrupted'
        and v['formal_completion'] is False and manifest[k].get('status')=='failed'
        and v['run_id']==manifest[k].get('run_id') and v['exit_code']==manifest[k].get('training_exit_code')
        and recorded_hash(OUT/'r2'/k/'manifest.json')==v['original_manifest_sha256']
        and recorded_hash(fu/(k+'-timeline.tsv'))==v['test_table_sha256']}
    for k in ('S1','P1','U1'):
        if manifest[k].get('restart_of') and progress[k].get('at','')<manifest[k]['created_at']:
            progress[k]={}
    passed=[k for k,v in manifest.items() if v.get('status')=='complete' and v.get('training_verified') and
        v.get('training_exit_code')==v.get('evaluation_exit_code')==0 and v.get('checkpoint_sha256')
        and all((OUT/'r2'/k/p/'result.json').exists() for p in ('raw','ema'))]
    verified=[k for k,v in manifest.items() if v.get('training_verified') and v.get('checkpoint_sha256')]
    active=[k for k,v in manifest.items() if v.get('status') in ('preparing','training','evaluating')]
    ds=sorted((read(p) for p in (OUT/'diagnostic').glob('*/summary.json')),key=lambda d:d['at'])
    dates=[read(OUT/'r0/gpu.json')['at']]+[d['at'] for d in ds]
    w1=OUT/'parallel/w1-finish-20261213'
    post_done=(w1/'sealed.json').is_file() and (w1/'release.json').is_file() and (
        manifest['W1'].get('training_exit_code')==143 and manifest['W1'].get('run_id')==read(w1/'sealed.json')['run'])
    if post_done:dates.append(read(w1/'release.json')['at'])
    admission=OUT/'parallel/w1-admission-20261213'
    reviewed=post_done and all((admission/f).is_file() for f in (
        'parent.json','checks.json','activation.json','admission.json','W2-input.json','W4-input.json'))
    if reviewed:
        cert=read(admission/'parent.json')
        activated=read(admission/'activation.json')
        reviewed=(recorded_hash(admission/'parent.json')==read(admission/'admission.json')['certificate']
             =='d58c157d17c72f9ac581ff7583a248e4d368dd8d8ff110e0de1e8535e438feb8'
             and cert['accepted'] and cert['parent_only'] and cert['formal_completion'] is False
             and cert['run_id']==manifest['W1']['run_id'] and cert['exit_code']==143
             and cert['original_state_sha256']==recorded_hash(OUT/'r2/W1/manifest.json')
             and activated['checks_sha256']==recorded_hash(admission/'checks.json') and activated['armed']
             and all(read(admission/(c+'-input.json'))['parent_checkpoint_sha256']==cert['checkpoint_sha256']
                     for c in ('W2','W4')))
        if reviewed:dates.append(activated['at'])
    mix14=OUT/'parallel/mix-20261214'
    mode_path=OUT/'parallel/mixing-20261212/feedback.json'
    gate_watch=read(mode_path) if mode_path.exists() else {}
    afternoon=OUT/'parallel/status-20261215-pm/results.json'
    o1=read(afternoon)['O1'] if afternoon.exists() else {}
    blocked_probe=(o1 and o1['worker']['run_id'] is None and o1['probe_exit']!=0
                   and o1['steps'][-1]['grad_finite'] is False and o1['steps'][-1]['window']==256
                   and o1['probe_metadata']['config_sha256']==config['O1']['config_sha256'])

    so=OUT/'parallel/o1-20261215'
    ready=read(so/'admission.json') if (so/'admission.json').is_file() else {}
    agreed=read(so/'approval.json') if (so/'approval.json').is_file() else {}
    dual_ok=(bool(agreed) and ready.get('key')==agreed['key'] and agreed['formal_seed']==1
             and agreed['formal_parent'] is None and not agreed['strict_random_shortcut_passed']
             and (so/'resource-status.json').exists() and recorded_hash(so/'resource-status.json')==agreed['resource_status_sha256']
             and read(so/'resource-status.json')['status']=='dual_verified'
             and all((so/f).is_file() and recorded_hash(so/f)==h for f,h in agreed['previous'].items()))
    f2_release=mix14/'F2-owner-exit.json'
    f2_post=(f2_release.is_file() and manifest['F2'].get('training_exit_code')==134 and
             read(f2_release)['run_id']==manifest['F2'].get('run_id') and
             read(f2_release)['manifest_sha256']==recorded_hash(OUT/'r2/F2/manifest.json'))
    if f2_post:dates.append(read(f2_release)['at'])
    cpu=OUT/'parallel/cpu-20261212/analysis.json'
    if cpu.is_file():dates.append(read(cpu)['at'])
    mix=OUT/'parallel/mixing-20261212/feedback.json'
    if mix.is_file():dates.append(read(mix)['at'])
    evening=OUT/'parallel/throughput-20261212'
    if (evening/'rates.json').is_file():dates.append(read(evening/'rates.json')['at'])
    pinned=OUT/'parallel/mjx310-20261212/handoff.json'
    if pinned.is_file():dates.append(read(pinned)['at'])
    pm=OUT/'parallel/status-20261212-pm'
    failure=read(pm/'P1-incident.json') if (pm/'P1-incident.json').is_file() else {}
    failed_p1=bool(failure and manifest['P1'].get('run_id')==failure['run_id'] and manifest['P1'].get('status')=='failed')
    recovery=OUT/'parallel/p1-retry-20261212'
    recovered_p1=bool(manifest['P1'].get('restart_of') and manifest['P1']['restart_of']==failure.get('run_id'))
    if (recovery/'handoff.json').exists():dates.append(read(recovery/'handoff.json')['at'])
    if failed_p1:
        audit=read(pm/'rates.json')
        dates.append(audit['measured_at'])
        p1=next(r for r in audit['tracks'] if r['code']=='P1')
        progress['P1']=dict(progress['P1'],epoch=p1['epoch'],train_loss=failure['training_loss_at_4470'],
                          last_validation_epoch=failure['first_nonfinite_validation'],validation_loss='NaN')
    for k,m in manifest.items():
        dates.extend(v for v in [m.get('created_at'),m.get('training_started'),m.get('finished'),m.get('training_finished'),progress[k].get('at')] if v)
    status={'training':'训练中','preparing':'准备中','blocked_parent':'缺少父模型','blocked_diagnostic':'诊断未过',
        'failed':'失败','evaluating':'评估中','evaluation_incomplete':'评估未过','complete':'完成'}
    desc='全部 15 项已完成本机核验' if len(passed)==15 else '阶段报告'
    lines=['# NeuralActuator　D54 原始复现'+desc,'',
       '最近证据时间为 '+max(dates).replace('T',' ').split('+')[0]+'（北京时间）。'+
       f'正式训练及两种参数评估通过 **{len(passed)}/15** 项。'+('训练输出已核验的配置包括 '+'、'.join(verified)+'。' if verified else '尚未取得通过完整核验的自训模型。')+
       ('快照中正在处理 '+'、'.join(active)+'。' if active else '快照中没有正在执行的正式训练。'),'',
       '本轮只使用 D54，目标为北京时间 2026 年 12 月 17 日 22:00。[17:57 六路实测及重训核验](parallel/throughput-20261212/README.md)已纳入新 P1 与 U1 的原始进度，之前两个旧尝试单独保留。独立评估与发布另需时间。[补位条件](parallel/backfill-20261212/README.md)。','',
       *(['[F1 和 U1 故障复算与 W2 启动](parallel/fu-20261214/README.md)记录两次人工中止、关闭后的完整事件和 W2 实际缓存加载。中止不计正式完成，队列保留原退出码。',''] if closed else []),
       *(['[12 月 14 日加速记录](parallel/accelerate-20261214/README.md)包含 S1 切窗预编译、候补作业加载核验和双客户端实际对照。独立构建不计训练轮次。',''] if (OUT/'parallel/accelerate-20261214/README.md').exists() else []),
       *(['[12 月 14 日实测](parallel/mix-20261214/README.md)区分在更新、已结束但仍占卡和诊断编译。F2 早停后经单客户端释放，退出 134，独立复算单列。',''] if f2_post else []),
       *(['[独立 CUDA 与 MPS 混跑实测](parallel/mixing-20261212/README.md)覆盖七段负载变化。后续普通补位将比较含验证与测试耗时的每小时训练量。[调度快照](parallel/mixing-20261212/feedback.json)与正式结果分开记录。',''] if mix.is_file() else []),
       *(['[CPU 并行图表与核验](parallel/cpu-20261212/README.md)按测试记录更新逐任务关节图。阶段走势仅反映训练中的测试，正式结果仍采用原始选模和后续滚动评估。',''] if cpu.is_file() else []),
       *(['[CPU 核数与训练耗时对照](parallel/cpu-scale-20261212/README.md)单独记录 U1 同一批输入在 4 核与 12 核下的编译、更新与采样耗时。诊断更新不计入原训练进度。',''] if (OUT/'parallel/cpu-scale-20261212/step.json').is_file() else []),
       *(['[后续补位与 S1 显存保护](parallel/dispatch-20261212/README.md)已随 CPU 监听器升级启用。首次正式补位前，回放数据只用来核验调度判断。',''] if (OUT/'parallel/dispatch-20261212/confirmed.json').is_file() else []),
       *(['[核心训练优先与动态补位](parallel/core-20261212/README.md)已经启用。当时保留了 U1、U2，后续状态以正式训练表为准。新扩展任务在核心训练和评估期间等待。',''] if (OUT/'parallel/core-20261212/confirmed.json').is_file() else []),
       *(['[电脑、Orin NX 与第二平台的离线准备](preparation-20261212/README.md)独立于 R2 正式成绩。板端已用 GPU 对公开 OMX 录制输入做逐帧推理。未开展 PiPER H 实机控制。',''] if (OUT/'preparation-20261212/README.md').is_file() else []),
       *(['[W1 早停及退出异常核验](parallel/w1-finish-20261213/README.md)保留原始退出码 143，独立回放与正式队列验收分列。W3 依赖 W2。',''] if post_done else []),
       *(['[12 月 13 日 23 时六路进度、S1 梯度与剩余工期](parallel/status-20261213-late/README.md)使用保存权重和现场速率。估算包含跑满预算与提前停止的情景。',''] if (OUT/'parallel/status-20261213-late/README.md').exists() else []),
       *(['[W1 父模型专项验收](parallel/w1-admission-20261213/README.md)通过。仅 W2 与 W4 可复用第 13600 轮 best_test。按实际可用资源补位，每项先做原窗口 GPU 预检。W1 未计入正式完成数。',''] if reviewed else []),
       '## 环境和输入','',
       'RTX PRO 6000 Blackwell Server Edition，计算能力 12.0，驱动 595.58.03，初检可用 97,252 MiB。容器 CPU 配额为 25 核，内存上限 120 GiB，无交换。独立 Python 3.10.22，JAX / jaxlib 0.6.2 与 CUDA 12。首批运行使用 MuJoCo / MJX 3.17.0。原环境 GPU 同步和 NVIDIA EGL 通过。探针的默认 x64 为关闭，作者三份训练程序在加载 MJX 时均明确启用 x64，未从外围覆盖。','',
       *(['12 月 12 日 12:18:58 起，[后续九项预检、训练与评估](parallel/mjx310-20261212/README.md)固定使用 MuJoCo 和 MJX 3.10.0。W1、F1、F2、U2 及 P1、U1 的首次尝试使用 3.17.0。P1 和 U1 重训采用 3.10.0。实际训练以单项运行清单为准。',''] if pinned.is_file() else []),
       '原始版本 3926da3。核验 643 个文件、485 条 CSV 路径、474 个内容对象、11 份公开权重和 16 份原始配置。保留原始重复和划分。Franka 训练与测试重合一组、验证与训练重合 30 份，无法用该分数证明数据独立。详见 [R0](r0/verified.json) 和 [原始划分](r0/splits.tsv)。','',
       '## 同进程滚动预检','',
       '每个配置使用各自独立进程，保留状态切换窗口。表内为 NVML 整卡和进程采样峰值、进程树 RSS 峰值及峰值 CPU 百分比。单核记为 100%。时间单位为秒，显存和主存单位为 GiB。两次同步均要求参数实际改变。原优化器跳过非有限梯度的次数另列，不能把跳过计为有效更新。','',
       '|任务|步数|批量|整卡|进程|RSS|CPU %|计算图转换|XLA 编译|首次有效更新|再次有效更新|跳过|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in ds:
        for r in d['windows']:
            lines.append(f"|[{r['job']}](diagnostic/{d['directory']}/windows.tsv)|{r['window']}|{r['batch']}|{r['card_mib']/1024:.2f}|{r['process_mib']/1024:.2f}|{r['rss_mib']/1024:.2f}|{r['cpu_pct']:.0f}|{r['lower_s']:.2f}|{r['compile_s']:.2f}|{r['first_sync_s']:.3f}|{r['next_sync_s']:.3f}|{r['skipped_nonfinite']}|")
    if not ds:lines.append('|待预检结束|—|—|—|—|—|—|—|—|—|—|—|')
    groups=sorted((OUT/'parallel').glob('*/start.json'))
    expansion=OUT/'parallel/expansion-20261212'
    if groups and not (expansion/'production/launch.json').is_file():
        g=read(groups[-1])
        a=g['measured_speed_ratio']
        lines+=['','## 并行调度与证据','',
          '早期使用项目独立 MPS 服务并发启动的配置为 '+ '、'.join(g['lanes'])+'，实际运行状态见下表。并发会延长单个任务每轮的时间。','',
          '在现有 W1 旁并发三个隔离负载后，128 步和 320 步压力段的折算吞吐分别为单进程的 '+f"{a['128']:.2f}、{a['320']:.2f} 倍。后者只有新负载切入 320 步，原进程按实际课程运行。两组均为短时对照，未用来反推整条队列完成日。峰值按独立进程叠加估算，另留 1 GiB 后预留 "+f"{g['reserve_after_1gib_overhead']/1024:.2f} GiB。原始串行派发记录保留。[并行证据](parallel/)。"]
    if (expansion/'production/launch.json').is_file():
        e=read(expansion/'production/launch.json')
        a=read(expansion/'isolated-replay/decision.json')
        tabdata=a['totals']
        lines+=['','## 12 月 12 日并行组','',
                '初次扩容选择 '+str(a['selected_width'])+' 路。W1 延续原进程。F1、F2 保留退出 134 的旧运行，在独立目录按种子 0 重新首训。S1 首次运行于第 2495 轮连续 50 次 NaN 后退出 1。独立重训状态见 S1 条目。新正式训练不接入诊断 MPS 服务。','',
                '|对照并发数|固定工作包合计秒|W1 实际事件|','|---:|---:|---:|']
        for row in tabdata:lines.append(f"|{row['jobs']}|{row['total_matched_s']:.2f}|{row['W1_actual_events']}|")
        lines+=['','各档位执行相同数量的候选更新，并同时要求在训 W1 达到相同的最低进度。W1 实际推进量仍有差别。[对照明细](parallel/expansion-20261212/isolated-replay/widths.tsv) · [W1 进度补偿估算](parallel/expansion-20261212/isolated-replay/resident-credit.tsv) · [完整时间线](parallel/expansion-20261212/)。']
    if (OUT/'parallel/gradient-audit-20261212/summary.json').exists():
        lines+=['','## 在训模型的梯度核验','',
            '12 月 12 日上午的[六项梯度核验](parallel/gradient-audit-20261212/README.md)显示，W1、F2、U1、U2 早期批次在 CPU 上复现与 S1 相同的非有限梯度，正式检查点也显示更新跳过。上午抽查的六个批次梯度均有限。下午 P1 首次训练因 NaN 损失退出，另见[失败证据](parallel/status-20261212-pm/P1-incident.json)。累计跳过量来自检查点反推，原训练进程没有输出逐步梯度计数。']
    if (evening/'replays.tsv').is_file():
        lines+=['','12 月 12 日傍晚，新 P1 和 U1 的两次检查点快照共复算四个完整批次，抽查的梯度均有限。见[逐批实测](parallel/throughput-20261212/replays.tsv)与[权重反推](parallel/throughput-20261212/updates.tsv)。']
    lines+=['','预检只证明所测形状在当时的资源下可执行。下表以 TensorBoard 已写入的训练损失事件确认正式训练是否跑完该轮。原始训练日志不含逐轮优化器跳过标志，无法由损失事件单独确定该轮是否改变参数。历史两台电脑均只记录到零基 1999，在 2000 轮申请约 6.52 GiB 失败。D54 的 W1 从随机初始化开始。首次外围诊断将参数未变化误判为失败，随后汇总时间键重复。保留[该次现场](diagnostic/weight_all-oss6r5e1/exit.json)，另开目录核对原始优化器跳过标志。','',
       '## 正式训练和评估','',
       '|编号|实验|原配置|父项|上限|批量|状态|最近零基轮次|首次 256 / 320|训练退出 / 主评估退出|',
       '|---|---|---|---|---:|---:|---|---:|---|---|']
    for k,(job,name,table) in JOBS.items():
        m=manifest[k];c=config[k];s=c['settings'];z=progress[k];f=z.get('first_logged_epoch_per_window',{})
        link='['+k+'](r2/'+k+'/manifest.json)' if m else k
        state=status.get(m.get('status'),'待执行')
        if k in closed:state='误差恶化后人工中止，未完成'
        if not m or m.get('status')=='pending':
            if k=='O1' and blocked_probe:
                state='[12 月 15 日 256 步预检未过](parallel/status-20261215-pm/results.json)，未正式启动'
                if dual_ok:
                    stage={'waiting':'等待空位，载荷优先','registering':'注册中','blocked':'补位异常','exited':'工作进程已退出，待核验'}.get(ready.get('mode'),'查补位回执')
                    state='[双重核验通过](parallel/o1-20261215/README.md)，'+stage
            if k==gate_watch.get('candidate') and gate_watch.get('reason')=='extended_deferred_for_core':
                state='等待核心任务释放优先级'

        if f2_post and k=='F2':state='达到早停，释放 MPS 客户端后退出 134'
        if post_done and k=='W1':state='达到早停，进程退出 143'
        if post_done and k in ('W2','W3','W4') and (not m or m['status']=='pending'):
            state='父链待核验'
            if reviewed:
                if k=='W3':state='等待 W2 通过' if 'W2' not in passed else '等待资源和预检'
                elif k in read(admission/'admission.json')['spent']:state='预检或启动异常，待核查'
                else:state='父模型已验收，等待资源和预检'
        if (not m or m['status']=='pending') and gate_watch.get('reason')=='qualifying_payload' and gate_watch.get('candidate')==k:
            state='已自动补位，GPU 预检中'
        if k in ('P2','P3') and not m and manifest['P1'].get('status') in ('failed','evaluation_incomplete'):state='父链阻塞'
        first=' / '.join(str(f.get(str(w),'未见')) if w in s.get('curriculum_steps',[])+[s['rollout_steps']] else '不适用' for w in (256,320))
        lines.append(f"|{link}|{name}|{job}|{c['parent'] or '无'}|{s['epochs']}|{s['batch_size']}|{state}|{fmt(closed[k]['last_logged_epoch'] if k in closed else z.get('epoch',m.get('epoch')))}|{first}|{fmt(m.get('training_exit_code'))} / {fmt(m.get('evaluation_exit_code'))}|")
    lines+=['','每个编号链接到独立清单。W4 使用 W1 的 best_test，W3 从首轮使用 320 步。测试参与原始选模和早停。OMX 的提示文字写 forceZ，实际判断采用任务的 Force。按作者发布说明读取 best_test，末次载荷微调 W3 以 EMA 为主。外部 R2-M 未在 D54 计分。','']
    for k,m in manifest.items():
        if not m:continue
        z=progress[k]
        lines.append(f"### {k}　{JOBS[k][1]}")
        lines.append('')
        if k in closed:
            e=closed[k]
            lines+=[f"第 {e['last_logged_epoch']} 轮为[关闭日志](parallel/fu-20261214/closed.json)中的最后训练事件。周期权重只到第 {e['periodic_weight_epoch']} 轮。训练中止前的观察器快照到第 {e['earlier_observer_epoch']} 轮。下方损失取自该快照。未达到早停或训练上限，不能等价续训。",'']
        if k=='F2' and f2_post:
            lines+=['[F2 独立复核](parallel/mix-20261214/README.md)保留本次第 16800 轮早停、保存、测速和 Done 后的真实退出码 134。本次经授权释放与 12 月 12 日第一次扩容故障属于两次独立运行。CPU 复算覆盖两条轨迹，正式验收仍空缺。','']
        if k=='W1' and post_done:
            lines+=['第 13800 轮满足作者早停条件，模型与计时写完后进程长时间未退出。按授权关闭该独立进程。独立 CPU 复查 9 条轨迹，末次参数通过 9/9 条早停条件。第 13600 轮 best_test 的 raw 和 EMA 已单列复核，原始队列仍保留非零退出记录。','']
        if k=='U1' and m.get('restart_of'):
            lines.append('已在原第 6600 轮周期保存后按授权结束旧运行。独立重训使用 3.10.0、原始种子 0 和完整课程。[新运行与预检证据](parallel/u1-retry-20261212/README.md)。')
        if k=='P1' and recovered_p1:
            lines.append('P1 新运行使用独立 CUDA、MuJoCo 与 MJX 3.10.0，按原种子 2 从头训练。原第 4471 轮 NaN 退出属于历史尝试。[重训与 GPU 预检](parallel/p1-retry-20261212/README.md)。')
        if k=='P1' and failed_p1:
            lines.append('原观察器快照停在第 4457 轮。此处按原始 TensorBoard 与控制台补充，第 4470 轮验证首次出现 NaN，第 4471 轮训练损失为 NaN 并退出 1。P2、P3 暂无可用父权重。[专项记录](parallel/status-20261212-pm/README.md)。')
        if k=='S1' and (OUT/'parallel/s1-20261212/restart.json').is_file():
            retry=read(OUT/'parallel/s1-20261212/restart.json')
            lines.append('首训已保留。[S1 梯度对照与独立环境](parallel/s1-20261212/README.md)使用官方 MuJoCo / MJX 3.10.0。最近一次[重训调度记录](parallel/s1-20261212/restart.json)为 `'+retry['stage']+'`。等待、预检与正式训练分别记录。')
            if retry['stage'] in ('gpu_release_check','gpu_preflight','gpu_passed'):
                lines.append('已取得资源，正在进行官方模型或长窗口资格检查。此处仍保留首训失败记录，待原队列分配独立新目录。')
            if retry['stage']=='waiting_for_capacity':
                lines.append('等待可用显存和并发空位。允许在其他训练进行时执行 S1 独立 CUDA 预检。正式启动仍须通过 GPU 官方权重复算和全部窗口。')
            elif retry['stage']=='waiting_for_release':
                lines.append('当时尚未重启正式训练。等待本轮六项及其评估释放整卡，再执行 GPU 复核。')
        if m.get('restart_of'):
            lines.append(f"当前训练从随机初始化独立开始，编号 {m['run_id']}。原运行 {m['restart_of']} 保存在[历史记录](parallel/expansion-20261212/old-attempts/{k}/{m['restart_of']}/)，二者分别计数。")
        if z:
            lines.append(f"最近记录的训练损失 {fmt(z['train_loss'])}，第 {fmt(z['last_validation_epoch'])} 轮验证损失 {fmt(z['validation_loss'])}。[训练事件](r2/{k}/milestones.tsv)。")
            if z.get('test_count') and (OUT/'r2'/k/'tests.tsv').is_file():
                tests=tsv(OUT/'r2'/k/'tests.tsv')
                require_row=next(t for t in reversed(tests) if int(t['epoch'])==z['last_test_epoch'])
                test_max=float(require_row['Test/Max_deg'])
                lines.append(f"已完成 {z['test_count']} 次训练中测试。最近一次为第 {z['last_test_epoch']} 轮，最差关节均值 {test_max:.4f}°。历史最低为第 {z['best_logged_test_epoch']} 轮的 {z['best_logged_max_deg']:.4f}°。[测试记录](r2/{k}/tests.tsv)。")
            if m.get('nan_abort') and k=='S1' and not m.get('restart_of'):
                lines.append('最后一条有限训练损失在第 2445 轮。第 2446 至 2495 轮出现连续 50 次 NaN，作者程序退出 1。中间权重未当作完成结果。')
            if (OUT/'r2'/k/'training.png').is_file():lines+=['',f'![训练与验证曲线](r2/{k}/training.png)']
        if k in passed:
            v=m['parameter_variant'];data=read(OUT/'r2'/k/v/'result.json')
            lines+=['',f"主参数为 {v}。[{data['n_tasks']} 个任务](r2/{k}/{v}/tasks.tsv)共 {data['n_steps']} 步。选中检查点 SHA-256 为 `{m['checkpoint_sha256']}`。"]
            if data['paper_cells']:lines.append(f"原表逐格在显示精度内的有 {data['within_display_precision']} / {data['paper_cells']}，其中未覆盖 {data['unavailable']} 格。")
        if k not in closed and m.get('status') in ('failed','evaluation_incomplete','blocked_parent','blocked_diagnostic'):
            lines+=['','待核验的失败或依赖为 '+str(m.get('failure_type') or m.get('failed_variants') or m.get('reason'))+'。原始错误与资源采样保存在该次实验目录。']
        lines.append('')
    lines+=['## 论文对照与下一阶段','',
     '[R1 官方权重](r1/README.md)完成 21 条轨迹共 15,037 步。表 IV 和 V 的逐格吻合分别为 23/216 与 7/126。接触任务 300 步平均力误差与原表接近，负 Z 方向仍有约 0.202 N 的差异。七项载荷前 100 步仅有 300/700 帧标载，四项抓放均未标载。现有证据支持复算公开文件，不能确定原论文每个表格所用的精确切窗、数据版次和检查点。','',
     '尚不能进入整篇验收或冻结。仍需外部 R2-M 正式记录、作者未公开的精确实验配方与原设备试次，包括 100 g 示教、完整专家命令、策略与校准材料。原设备和 PiPER H 未执行实机动作。NX 仅做公开数据的离线直接前向。','',
     '## 现场查看','',
     '在发布电脑执行下列命令。P1 由 na96-backfill 管理，普通补位由 na96-u1-retry 管理，na96-throughput 负责协调空位和 W2、W4，na96-exit-watch 只处理日志已结束的进程。旧 na96-original 的退出记录只属于旧队列。实际进展以服务器进程和各次回执为准。','',
     '```powershell','ssh d54 "cd ~/autodl-tmp/neuralactuator-server96 && bash project/server96/status.sh"','```']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    (OUT/'STATUS.md').write_text(render(),encoding='utf-8')
