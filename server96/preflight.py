"""Gated R0 -> R1 -> diagnostic. Failed attempts stay in their own directories."""
from common import *
from audit import audit
from evaluate import evaluate,WEIGHTS
from measure import observe,wait_idle,check_free
import shutil,time,traceback,tempfile
def attempt(parent,slug):
    parent.mkdir(exist_ok=True,parents=True)
    return Path(tempfile.mkdtemp(prefix=slug+'-',dir=parent))
def link_inputs(dest):
    for item in SRC.iterdir():
        if item.name in ('outputs','checkpoints','__pycache__'):continue
        (dest/item.name).symlink_to(item,target_is_directory=item.is_dir())
def r0():
    data=audit(PUBLIC/'r0')
    initial=wait_idle()
    write(PUBLIC/'r0/resources.json',initial)
    write(STATE/'environment.json',env_info())
    sp.run([sys.executable,HERE/'probe.py'],check=True)
    sp.run([sys.executable,KIT/'offline/egl_probe.py',ROOT],check=True)
    shutil.copyfile(ROOT/'egl-probe.json',PUBLIC/'r0/egl.json')
    shutil.copyfile(ROOT/'state/freeze.txt',PUBLIC/'r0/requirements.txt')
    return data
def r1(job):
    ck=ROOT/'assets'/WEIGHTS[job]
    want=next(r['sha256'] for r in tsv(PUBLIC/'r0/weights.tsv') if r['file']==ck.name)
    raw=attempt(ROOT/'r1',job)
    out=PUBLIC/'r1'/job
    checks=evaluate(job,SRC,ck,want,'release',raw/'official',out)
    assert all(x>=0 for x in checks['dev2_max_abs_delta'].values())
    write(STATE/(job+'.release.json'),dict(verified=now(),raw=str(raw/'official'),ck=want,results=sha(out/'result.json')))
    print('Release check',job,checks)
def diagnostic(job):
    d=attempt(ROOT/'diagnostics',job)
    link_inputs(d)
    out=PUBLIC/'diagnostic'/d.name
    out.mkdir(parents=True)
    result=observe([sys.executable,str(HERE/'diag.py'),job],d,d,True)
    for name in ('updates.json','events.jsonl','passed.json','peak.json','exit.json'):
        if (d/name).exists():shutil.copyfile(d/name,out/name)
    text=(d/'console.log').read_text(errors='replace')
    bad=any(s in text.lower() for s in ('resource_exhausted','out of memory','failed to allocate','cuda_error_out_of_memory'))
    ok=result['exit_code']==0 and (d/'passed.json').exists() and not bad
    stat=dict(directory=d.name,job=job,status='passed' if ok else 'failed',oom_signal=bad,**result)
    rows=[]
    if ok:
        u=read(d/'passed.json')['updates']
        for i,h in enumerate((128,256,320)):
            attempts=[r for r in u if r['window']==h]
            compiled=attempts[0]
            first,second=[r for r in attempts if r['accepted']]
            peak=result['peaks'][str(h)]
            assert first['window']==second['window']==h and first['finite'] and second['finite']
            assert peak['compute_processes']==1 and peak['card_mib']>0 and first['backend']==second['backend']=='gpu'
            rows.append(dict(job=job,window=h,batch=first['batch'],attempts=len(attempts),
                skipped_nonfinite=sum(not r['grad_finite'] for r in attempts),
                nan_in_outputs=any(r['nan_in_outputs'] for r in attempts),x64=first['x64'],
                lower_s=compiled['lower_s'],compile_s=compiled['xla_compile_s'],
                first_sync_s=first['update_s'],next_sync_s=second['update_s'],xla_temp_bytes=compiled.get('xla_temp_bytes'),
                allocator_peak_bytes_cumulative=second['peak_allocator_bytes'],loss1=first['loss'],loss2=second['loss'],
                finite=True,oom=False,backend=first['backend'],**peak))
        tab(out/'windows.tsv',rows)
    stat['windows']=rows
    write(out/'summary.json',stat)
    write(STATE/(job+'.diagnostic.json'),stat)
    print('DIAGNOSTIC',job,stat)
    return ok
def gate():
    data=read(PUBLIC/'r0/jobs.json')
    for key in ('gpu','egl','verified'):assert (PUBLIC/('r0/'+key+'.json')).is_file()
    assert read(PUBLIC/'r0/gpu.json')['backend']=='gpu'
    for code in ('W1','S1'):
        job=JOBS[code][0]
        ack=read(STATE/(job+'.release.json'))
        assert ack['results']==sha(PUBLIC/'r1'/job/'result.json')
        assert read(PUBLIC/'r1'/job/'result.json')['evaluation_exit_code']==0
        a=read(STATE/(job+'.diagnostic.json'))
        assert a['status'] in ('failed','passed') and a['job']==job
        if a['status']=='passed':assert [r['window'] for r in a['windows']]==[128,256,320]
    other=audit(STATE/'after_diagnostics')
    assert other==data
    for name in ('files.tsv','weights.tsv','splits.tsv','jobs.json'):
        assert sha(STATE/'after_diagnostics'/name)==sha(PUBLIC/'r0'/name)
    write(PUBLIC/'r0/recheck.json',read(STATE/'after_diagnostics/verified.json'))
    write(STATE/'gate.json',dict(at=now(),jobs=sha(PUBLIC/'r0/jobs.json'),source=sha(PUBLIC/'r0/files.tsv')))
def main():
    if (STATE/'gate.json').exists():raise RuntimeError('Preflight already recorded')
    r0()
    for job in ('weight_all','force_sensor'):
        if not (STATE/(job+'.release.json')).is_file():r1(job)
    for job in ('weight_all','force_sensor'):
        path=STATE/(job+'.diagnostic.json')
        if not path.is_file():diagnostic(job)
    gate()
if __name__=='__main__': main()
