"""User-approved one-off F2 only. No general MPS termination policy."""
from mix14_seal import (HERE14,PUB14,F2,TARGET,SID,PEERS,RUN,PIPE,inspect,
                        clients,control,servers,procs,read,write,now,sha,psutil,Path)
from fill_dispatch import pidfd
from mix_gate import outstanding,rt
from exit_watch import files,stable
import sys,fcntl,os,signal,select,time
DIGEST='750457ed028da52907f77f7cae2ad82d5e9e5d25868c783aea6da90b95f56374'
def confirm(fd):
    assert not sys.flags.optimize and not select.select([fd],[],[],0)[0]
    assert not outstanding(rt.AREA)
    ref=read(HERE14/'reference.json')
    d=HERE14/ref['directory']
    assert d.resolve()==d and d.parent==HERE14
    assert sha(d/'sealed.json')==sha(PUB14/'F2-sealed.json')==ref['sha256']==DIGEST
    proof=read(d/'sealed.json')
    m,stamps,current=inspect()
    assert [list(v) for v in stamps]==ref['stamp'] and current['pid']==TARGET==69057 and SID==68876
    assert proof['run_id']==m['run_id']==F2 and proof['raw_and_ema_finite']
    early=proof['early_stop']
    assert early['cause']=='author_early_stop' and early['epoch']==16800 and early['events']==16801 and early['tests']==168
    assert sha(d/'F2.json')==sha(PUB14.parents[1]/'r2/F2/manifest.json')
    assert proof['first']['io']==proof['last']['io']==current['io']
    for f,h in zip(files(m),[early['console_sha256'],early['log_sha256'],early['final_sha256'],early['log_copy_sha256']],strict=True):
        assert sha(f)==sha(d/f.name)==h
    assert sha(RUN/'code/NeuralActuator/outputs/no_load_with_gripper_params_best_test.pkl')==early['best_test_sha256']
    assert stable(m)==stamps and not any(f.path.endswith('.pkl') for f in psutil.Process(TARGET).open_files())
    assert int((PIPE/'nvidia-cuda-mps-control.pid').read_text())==68783
    row,=[s.split() for s in control('ps').splitlines() if s.split() and s.split()[0]==str(TARGET)]
    assert int(row[2])==SID and row[4] in os.readlink('/proc/self/ns/pid') and row[5]=='python'
    assert not select.select([fd],[],[],0)[0] and control('get_server_status 68876')=='ACTIVE'
    return current
def main():
    assert not sys.flags.optimize
    with (HERE14/'probe.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fd=pidfd(TARGET)
        current=confirm(fd)
        log=PIPE.parent/'logs/server.log'
        offset=log.stat().st_size
        with (HERE14/'F2-request').open('x') as f:print(now(),SID,TARGET,DIGEST,file=f)
        before=read(PUB14.parent/'mixing-20261212/feedback.json')
        confirm(fd)
        assert TARGET==69057 and SID==68876
        result=control('terminate_client 68876 69057')
        write(HERE14/'F2-response.json',dict(at=now(),response=result))
        print('returned',repr(result),flush=True)
        assert result in ('0','CUDA_SUCCESS')
        tail=log.read_bytes()[offset:].decode(errors='replace')
        assert 'client {PID: 69057, Context ID:' in tail and 'Client termination succeeded.' in tail
        assert 'fatal' not in tail.lower()
        host=None
        if not select.select([fd],[],[],8)[0]:
            p=psutil.Process(TARGET)
            assert p.ppid()==69056 and abs(p.create_time()-1797012182.81)<.01 and Path(p.cwd())==RUN/'code/NeuralActuator'
            assert control('get_server_status 68876')=='ACTIVE' and {68857,70067}<=clients(SID)
            assert not select.select([fd],[],[],0)[0]
            signal.pidfd_send_signal(fd,signal.SIGTERM)
            host='SIGTERM to F2 pidfd after acknowledged CUDA context termination'
            assert select.select([fd],[],[],30)[0]
        os.close(fd)
        assert servers()=={SID} and clients(SID)=={68857,70067} and control('get_server_status 68876')=='ACTIVE'
        assert set(PEERS.values())<=set(procs())
        write(PUB14/'F2-release.json',dict(at=now(),target=TARGET,run_id=F2,server=SID,
            mps_ack=result,server_log_success=True,signal=host,remaining_mps_clients=sorted(clients(SID)),
            live_peer_pids=PEERS,sole_authorized_run=True,seal_sha256=DIGEST,pre_signal_details=current,
            before_epochs={c:v['epoch'] for c,v in before['tracks'].items() if v}))
        print('F2 only exited, shared service active',flush=True)
if __name__=='__main__':main()
