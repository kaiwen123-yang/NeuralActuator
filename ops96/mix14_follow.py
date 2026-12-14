"""Read-only numerical checks after F2 exited. Keep the historical records intact."""
from common import *
import psutil,re,os,math,statistics
import paired_decay_1213 as decay
from mix14_seal import HERE14,PUB14,PEERS,PIPE,SID,F2,RUN,clients,servers,control,procs
from history import window

def main():
    assert os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(HERE14/'paired_decay_1213.py')=='c00d4cc4adc1ed381e9ebd02fc44e160b6b106788727b08176571f6ef12139be'
    before=read(PUB14/'F2-release.json')
    sealed=read(PUB14/'F2-sealed.json')
    assert sha(PUB14/'F2-sealed.json')==before['seal_sha256']
    assert before['mps_ack']=='0' and before['signal'] is None
    after=read(STATE/'jobs/F2.json')
    assert after['run_id']==F2 and after['status']=='failed' and not after['training_verified']
    assert after['training_exit_code']==read(RUN/'exit.json')['exit_code']==134 and not after['nan_abort']
    old=(HERE14/read(HERE14/'reference.json')['directory']/'console.log').read_bytes()
    post=(RUN/'console.log').read_bytes()
    assert post.startswith(old) and old.endswith(b'Done.\n')
    log=post[len(old):].decode(errors='replace')
    assert 'CUDA_ERROR_MPS_CLIENT_TERMINATED' in log and 'PjRtStreamExecutorBuffer::Delete()' in log
    os.environ['CUDA_MPS_PIPE_DIRECTORY']=str(PIPE)
    assert servers()=={SID} and clients(SID)=={68857,70067} and control('get_server_status 68876')=='ACTIVE'
    progress={};cfgs=read(PUBLIC/'r0/jobs.json')
    for c,pid in PEERS.items():
        m=read(STATE/'jobs'/(c+'.json'));d=ROOT/'runs'/m['run_id']
        assert psutil.Process(pid).cwd()==str(ROOT/m['training_path']) and pid in procs() and m['status']=='training'
        text=(d/'console.log').read_text(errors='ignore')
        k=int(re.findall(r'\|\s*(\d+)/'+str(m['max_epochs'])+r'\s+\[',text)[-1])-1
        assert k>before['before_epochs'][c]
        progress[c]=dict(pid=pid,before=before['before_epochs'][c],at_least_after=k,run_id=m['run_id'])
    write(PUB14/'F2-owner-exit.json',dict(at=now(),run_id=F2,training_exit_code=134,evaluation_exit_code=None,
          formal_completion=False,training_verified=after['training_verified'],sha256_exit=sha(RUN/'exit.json'),
          manifest_sha256=sha(STATE/'jobs/F2.json'),attribution='CUDA_ERROR_MPS_CLIENT_TERMINATED at PJRT buffer deletion AFTER management request',
          prior_hang_cause_confirmed=False,unchanged_peers_progress=progress,formal_clients=sorted(clients(SID))))
    print('survivors',progress,flush=True)
    records=[]
    prev={r['code']:r for r in read(PUBLIC/'parallel/status-20261213-late/paired.json')['checks']}
    for c in ('S1','U1','F1','U2'):
        v=decay.check(c);old=prev[c]
        assert v['run_id']==old['run_id'] and v['epoch']>=old['epoch']
        v['previous_epoch']=old['epoch'];v['additional_skips']=v['estimated_skips']-old['estimated_skips']
        assert v['additional_skips']>=0
        records.append(v)
    write(PUB14/'decay.json',dict(at=now(),checks=records,diagnostic_only=True,method='AdamW unused coordinates and EMA bounds; indirect evidence'))
    # Anchor the two transitions in error to prior real training events.
    trends=[]
    for c in ('F1','U1','S1','U2'):
        m=read(STATE/'jobs'/(c+'.json'));t=read(HERE14/('times-'+m['run_id']+'.json'))['train']
        for r in tsv(PUBLIC/'r2'/c/'tests.tsv'):
            epoch=int(r['epoch'])
            if epoch>=len(t):continue
            trends.append(dict(code=c,epoch=epoch,train_event_at=datetime.fromtimestamp(t[epoch],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                horizon=window(cfgs[c]['settings'],epoch),max_deg=float(r['Test/Max_deg']),finger_mm=float(r['Test/Grip_mm'])))
    tab(PUB14/'test-trends.tsv',trends)
    for c,limit in [('U1',20),('F1',50)]:
        print('threshold',c,next(row for row in trends if row['code']==c and row['epoch']>=9900 and row['max_deg']>limit))
if __name__=='__main__':main()
